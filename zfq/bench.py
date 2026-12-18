"""
Standard benchmarks with one evaluator for every method.

Every method runs through the same JAX forward pass of the same model. Only the 7 linear
weights per layer are swapped for that method's dequantized weights; the embedding, the
output layer and the norms stay at BF16 for everyone. Bits are counted on the linears only.

  python3 -m zfq.bench prep  MODEL_DIR --data DATA_DIR --out OUT
  python3 -m zfq.bench run   MODEL_DIR --out OUT --name NAME --table zfq_t3.25.npz --hellaswag 200
  python3 -m zfq.bench run   MODEL_DIR --out OUT --name NAME --gguf-f32 F32.gguf --gguf Q.gguf --kind ik|llama
  python3 -m zfq.bench table --out OUT --pairs "A|B;C|D"

Perplexity is llama.cpp style: the wikitext-2 test rows joined, cut into 512-token chunks;
each chunk scores tokens 256..511 given everything before them in the chunk.
HellaSwag uses the lm-eval-harness preprocessing; acc_norm divides by the ending's length in characters.
"""

import argparse
import gc
import json
import os
import re

import numpy as np

from .model import all_linear_names, forward
from .quantize import load_table
from .weights import gguf_linear_bits, gguf_linear_weights, load_hf


CHUNK = 512
HALF = CHUNK // 2


def clean_hellaswag(text):
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


# ---------------------------------------------------------------- data

def prepare(args):
    import pandas as pd
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
    os.makedirs(args.out, exist_ok=True)

    wiki = "".join(pd.read_parquet(os.path.join(args.data, "wikitext-2-raw-v1/test-00000-of-00001.parquet")).text)
    ids = np.array(tokenizer.encode(wiki).ids, np.int32)
    print("wikitext-2 test tokens", ids.size, "chunks", ids.size // CHUNK)
    np.save(os.path.join(args.out, "ppl.npy"), ids[: ids.size // CHUNK * CHUNK].reshape(-1, CHUNK))

    hellaswag = pd.read_parquet(os.path.join(args.data, "data/validation-00000-of-00001.parquet"))
    items = []
    for _, row in hellaswag.iterrows():
        context = clean_hellaswag(row.activity_label + ": " + row.ctx_a + " " + row.ctx_b.capitalize())
        endings = [clean_hellaswag(e) for e in row.endings]
        items.append({
            "ctx": tokenizer.encode(context).ids,
            "ends": [tokenizer.encode(" " + e).ids for e in endings],
            "chars": [len(" " + e) for e in endings],
            "label": int(row.label),
        })
    json.dump(items, open(os.path.join(args.out, "hs.json"), "w"))
    print("hellaswag items", len(items))


# ---------------------------------------------------------------- scoring

def load_method(args, tensors, names):
    """Replacement linear weights for the method and its bits, or (None, total bits at 16) for BF16."""
    shapes = {k: v.shape for k, v in tensors.items()}
    num_weights = sum(int(tensors[n].size) for n in names)

    if args.table:
        weights, bits_per_weight = load_table(args.table, names)
        return weights, bits_per_weight

    if args.gguf_f32:
        weights, _ = gguf_linear_weights(args.gguf_f32, names, shapes)
        if args.kind == "ik":
            bits = gguf_linear_bits(args.gguf, names)
        else:
            _, bits = gguf_linear_weights(args.gguf, names, shapes)
        return weights, bits / num_weights

    return None, 16.0


def perplexity(log_probs_fn, params, chunks):
    nll = []
    for i in range(0, len(chunks), 2):
        batch = chunks[i:i + 2]
        log_probs = log_probs_fn(params, batch)
        for j in range(len(batch)):
            targets = batch[j, HALF:CHUNK, None]
            nll.append(float(-np.take_along_axis(log_probs[j, HALF - 1:CHUNK - 1], targets, -1).sum()))
    return nll, float(np.exp(sum(nll) / (HALF * len(nll))))


def hellaswag(log_probs_fn, params, items, batch_size=8):
    sequences = []
    for k, item in enumerate(items):
        for ending in item["ends"]:
            sequences.append((k, (item["ctx"] + ending)[-160:], len(ending)))

    scores = np.zeros(len(sequences))
    for length in (64, 96, 128, 160):
        bucket = [i for i, (_, s, _) in enumerate(sequences) if length - 32 < len(s) <= length]
        for b in range(0, len(bucket), batch_size):
            ids = bucket[b:b + batch_size]
            x = np.zeros((batch_size, length), np.int32)
            for r, i in enumerate(ids):
                x[r, :len(sequences[i][1])] = sequences[i][1]
            log_probs = log_probs_fn(params, x)
            for r, i in enumerate(ids):
                tokens, ending_length = sequences[i][1], sequences[i][2]
                n = len(tokens)
                positions = np.arange(n - ending_length - 1, n - 1)
                scores[i] = log_probs[r, positions, np.array(tokens[n - ending_length:])].sum()

    scores = scores.reshape(len(items), 4)
    chars = np.array([item["chars"] for item in items])
    labels = np.array([item["label"] for item in items])
    correct = scores.argmax(1) == labels
    correct_norm = (scores / chars).argmax(1) == labels
    return correct, correct_norm


def run(args):
    import jax
    import jax.numpy as jnp

    tensors, config = load_hf(args.model_dir)
    names = all_linear_names(config)
    replacement, bits_per_weight = load_method(args, tensors, names)

    params = {k: jnp.array(v) for k, v in tensors.items() if k.startswith("model.")}
    tensors.clear()
    if replacement is not None:
        params.update({n: jnp.array(w) for n, w in replacement.items()})
        del replacement
    gc.collect()

    jitted = jax.jit(lambda p, t: jax.nn.log_softmax(forward(p, config, t)[0]))
    log_probs_fn = lambda p, x: np.asarray(jitted(p, jnp.array(x)))
    result = {"bpw": bits_per_weight, "chunk0": args.first_chunk}

    chunks = np.load(os.path.join(args.out, "ppl.npy"))[args.first_chunk:args.first_chunk + args.chunks]
    result["nll_chunks"], result["ppl"] = perplexity(log_probs_fn, params, chunks)
    print(args.name, "bpw", round(bits_per_weight, 4), "ppl", round(result["ppl"], 4), flush=True)

    if args.hellaswag:
        items = json.load(open(os.path.join(args.out, "hs.json")))[: args.hellaswag]
        correct, correct_norm = hellaswag(log_probs_fn, params, items)
        result.update(
            hs_acc=float(correct.mean()), hs_acc_norm=float(correct_norm.mean()),
            hs_ok=correct.astype(int).tolist(), hs_okn=correct_norm.astype(int).tolist(), hs_n=args.hellaswag,
        )
        print(args.name, "hellaswag acc", result["hs_acc"], "acc_norm", result["hs_acc_norm"], flush=True)

    results_path = os.path.join(args.out, "res.json")
    results = json.load(open(results_path)) if os.path.exists(results_path) else {}
    results[args.name] = result
    json.dump(results, open(results_path, "w"))


# ---------------------------------------------------------------- table

def table(args):
    results = json.load(open(os.path.join(args.out, "res.json")))
    rng = np.random.default_rng(0)

    print("| Method | Bits/weight (linears) | wikitext-2 PPL | HellaSwag acc_norm |\n|---|---|---|---|")
    for name, r in sorted(results.items(), key=lambda kv: -kv[1]["bpw"]):
        hs = f"{100 * r['hs_acc_norm']:.1f}% (n={r['hs_n']})" if "hs_n" in r else "-"
        print(f"| {name} | {r['bpw']:.2f} | {r['ppl']:.3f} | {hs} |")

    # Paired bootstrap: resample the same chunks (and tasks) for both methods.
    for pair in [p for p in (args.pairs or "").split(";") if p]:
        a, b = pair.split("|")
        x, y = np.array(results[a]["nll_chunks"]), np.array(results[b]["nll_chunks"])
        n = len(x)
        diffs = []
        for _ in range(10000):
            i = rng.integers(0, n, n)
            diffs.append(np.exp((x[i].sum() - y[i].sum()) / (HALF * n)) - 1)
        low, high = np.percentile(diffs, [2.5, 97.5])
        change = np.exp((x.sum() - y.sum()) / (HALF * n)) - 1
        line = f"PPL {a} vs {b}: {100 * change:+.2f}% CI [{100 * low:+.2f}, {100 * high:+.2f}]%"

        if "hs_okn" in results[a] and "hs_okn" in results[b]:
            u, w = np.array(results[a]["hs_okn"]), np.array(results[b]["hs_okn"])
            m = len(u)
            diffs = [(u[i] - w[i]).mean() for i in (rng.integers(0, m, m) for _ in range(10000))]
            low, high = np.percentile(diffs, [2.5, 97.5])
            line += f"; HellaSwag acc_norm {100 * (u - w).mean():+.1f} pts CI [{100 * low:+.1f}, {100 * high:+.1f}]"
        print(line)


def main():
    parser = argparse.ArgumentParser(description="zfq benchmarks")
    parser.add_argument("command", choices=["prep", "run", "table"])
    parser.add_argument("model_dir", nargs="?")
    parser.add_argument("--out", required=True)
    parser.add_argument("--data", help="folder with the wikitext and hellaswag parquet files (prep)")
    parser.add_argument("--name")
    parser.add_argument("--table", help="zfq table .npz from zfq.quantize")
    parser.add_argument("--gguf-f32", help="the GGUF file converted to F32 (for ik types) or the GGUF itself")
    parser.add_argument("--gguf", help="the quantized GGUF, for counting bits")
    parser.add_argument("--kind", choices=["ik", "llama"], default="llama")
    parser.add_argument("--hellaswag", type=int, default=0, help="number of HellaSwag tasks (0 = skip)")
    parser.add_argument("--chunks", type=int, default=64)
    parser.add_argument("--first-chunk", type=int, default=4,
                        help="skip the first chunks; our calibration mix uses wikitext-2 test tokens 0..2047")
    parser.add_argument("--pairs")
    args = parser.parse_args()
    {"prep": prepare, "run": run, "table": table}[args.command](args)


if __name__ == "__main__":
    main()
