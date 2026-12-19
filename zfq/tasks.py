"""
Benchmarks on six tasks, with a calibration file that shares nothing with any test text.

  python3 -m zfq.tasks calib MODEL_DIR --out x --wiki-train WT2_TRAIN.parquet --code LLAMA_CPP_DIR   (writes x)
  python3 -m zfq.tasks prep  MODEL_DIR --data DATA_DIR --extra TASKS_DIR --out OUT
  python3 -m zfq.tasks run   MODEL_DIR --out OUT --name NAME [--table T.npz | --gguf-f32 F.gguf --gguf Q.gguf --kind ik|llama]
  python3 -m zfq.tasks table --out OUT --pairs "A|B;..."

DATA_DIR holds wikitext-2-raw-v1/test-00000-of-00001.parquet and data/validation-00000-of-00001.parquet (HellaSwag).
TASKS_DIR holds arc_e.parquet, arc_c.parquet (allenai/ai2_arc test), piqa.parquet (baber/piqa validation)
and wino.parquet (allenai/winogrande winogrande_xl validation).
Every run scores the first --chunks wikitext-2 chunks and the first --items items of each task (defaults 128 and 500).

Multiple-choice tasks are scored like lm-eval-harness: the sum of log-probs of each answer given its context.
acc picks the highest sum, acc_norm divides by the answer's length in characters (Winogrande reports acc only;
there the contexts differ and the continuation is the same, "partial scoring").
"""

import argparse
import gc
import glob
import json
import os

import numpy as np

from .bench import clean_hellaswag, load_method
from .model import all_linear_names, forward
from .weights import load_hf

CHUNK, HALF, MAX_LEN = 512, 256, 256
TASKS = ["ppl", "hs", "arc_e", "arc_c", "piqa", "wino"]


# ---------------------------------------------------------------- calibration

def calib(args):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
    files = sorted(glob.glob(os.path.join(args.code, "common/*.cpp")) + glob.glob(os.path.join(args.code, "tools/*/*.cpp")))
    code = np.array(tok.encode("".join(open(f, errors="ignore").read() for f in files)).ids, np.int32)
    code = code[: code.size // 128 * 128].reshape(-1, 128)
    code = code[np.linspace(0, len(code) - 1, 16).astype(int)]

    wiki = np.array(tok.encode("".join(pq.read_table(args.wiki_train).column("text").to_pylist())).ids, np.int32)
    wiki = wiki[: wiki.size // 128 * 128].reshape(-1, 128)
    wiki = wiki[np.linspace(0, len(wiki) - 1, 16).astype(int)]  # spread over the whole TRAIN split

    out = np.empty((32, 128), np.int32)
    out[0::2], out[1::2] = wiki, code
    out.tofile(args.out)
    print("wrote", args.out, out.shape)


# ---------------------------------------------------------------- data

def prep(args):
    import pandas as pd
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
    enc = lambda s: tok.encode(s).ids
    D, out = args.data, args.out
    os.makedirs(out, exist_ok=True)

    text = "".join(pd.read_parquet(os.path.join(D, "wikitext-2-raw-v1/test-00000-of-00001.parquet")).text)
    ids = np.array(enc(text), np.int32)
    np.save(os.path.join(out, "ppl.npy"), ids[: ids.size // CHUNK * CHUNK].reshape(-1, CHUNK))

    def choices(context, answers, label):
        c = enc(context)
        return {"ctx": [c] * len(answers), "cont": [enc(a) for a in answers], "chars": [len(a) for a in answers], "label": int(label)}

    tasks = {}
    hs = pd.read_parquet(os.path.join(D, "data/validation-00000-of-00001.parquet"))
    tasks["hs"] = [choices(clean_hellaswag(r.activity_label + ": " + r.ctx_a + " " + r.ctx_b.capitalize()),
                           [" " + clean_hellaswag(e) for e in r.endings], r.label) for r in hs.itertuples()]

    for name, f in (("arc_e", "arc_e.parquet"), ("arc_c", "arc_c.parquet")):
        items = []
        for r in pd.read_parquet(os.path.join(args.extra, f)).itertuples():
            labels = list(r.choices["label"])
            if r.answerKey not in labels:
                continue
            items.append(choices("Question: " + r.question + "\nAnswer:", [" " + t for t in r.choices["text"]], labels.index(r.answerKey)))
        tasks[name] = items

    tasks["piqa"] = [choices("Question: " + r.goal + "\nAnswer:", [" " + r.sol1, " " + r.sol2], r.label)
                     for r in pd.read_parquet(os.path.join(args.extra, "piqa.parquet")).itertuples()]

    wino = []
    for r in pd.read_parquet(os.path.join(args.extra, "wino.parquet")).itertuples():
        i = r.sentence.index("_")
        rest = " " + r.sentence[i + 1:].strip()
        ctxs = [enc(r.sentence[:i] + o) for o in (r.option1, r.option2)]
        wino.append({"ctx": ctxs, "cont": [enc(rest)] * 2, "chars": [len(rest)] * 2, "label": int(r.answer) - 1})
    tasks["wino"] = wino

    json.dump(tasks, open(os.path.join(out, "tasks.json"), "w"))
    print({k: len(v) for k, v in tasks.items()}, "ppl chunks", ids.size // CHUNK)


# ---------------------------------------------------------------- scoring

def score_choices(log_probs_fn, params, items, tokens_per_batch=2048):
    seqs = []
    for k, it in enumerate(items):
        for c, a in zip(it["ctx"], it["cont"]):
            s = (c + a)[-MAX_LEN:]
            seqs.append((s, min(len(a), len(s) - 1)))
    scores = np.zeros(len(seqs))
    for length in range(32, MAX_LEN + 1, 32):
        bucket = [i for i, (s, _) in enumerate(seqs) if length - 32 < len(s) <= length]
        batch = tokens_per_batch // length
        for b in range(0, len(bucket), batch):
            ids = bucket[b:b + batch]
            x = np.zeros((batch, length), np.int32)
            for r, i in enumerate(ids):
                x[r, :len(seqs[i][0])] = seqs[i][0]
            lp = log_probs_fn(params, x)
            for r, i in enumerate(ids):
                s, m = seqs[i]
                n = len(s)
                scores[i] = lp[r, n - m - 1:n - 1].sum()
    out, p = [], 0
    for it in items:
        out.append(scores[p:p + len(it["cont"])])
        p += len(it["cont"])
    return out


def run(args):
    import jax
    import jax.numpy as jnp

    tensors, config = load_hf(args.model_dir)
    names = all_linear_names(config)
    replacement, bpw = load_method(args, tensors, names)
    params = {k: jnp.array(v) for k, v in tensors.items() if k.startswith("model.")}
    tensors.clear()
    if replacement is not None:
        params.update({n: jnp.array(w) for n, w in replacement.items()})
        del replacement
    gc.collect()
    def next_token_log_probs(p, t):
        lp = jax.nn.log_softmax(forward(p, config, t)[0][:, :-1])
        return jnp.take_along_axis(lp, t[:, 1:, None], -1)[..., 0]
    jitted = jax.jit(next_token_log_probs)
    lpf = lambda p, x: np.asarray(jitted(p, jnp.array(x)))

    rp = os.path.join(args.out, "res.json")
    R = json.load(open(rp)) if os.path.exists(rp) else {}
    res = R.get(args.name, {})
    res["bpw"] = bpw
    tasks = json.load(open(os.path.join(args.out, "tasks.json")))

    for task in args.tasks.split(","):
        if task in res:
            continue
        if task == "ppl":
            X = np.load(os.path.join(args.out, "ppl.npy"))[: args.chunks]
            nll = []
            for i in range(0, len(X), 2):
                lp = lpf(params, X[i:i + 2])
                for j in range(len(lp)):
                    nll.append(float(-lp[j, HALF - 1:CHUNK - 1].sum()))
            res["ppl"] = {"nll": nll, "value": float(np.exp(sum(nll) / (HALF * len(nll))))}
            print(args.name, "bpw", round(bpw, 4), "ppl", round(res["ppl"]["value"], 4), flush=True)
        else:
            items = tasks[task][: args.items]
            sc = score_choices(lpf, params, items)
            lab = np.array([it["label"] for it in items])
            ok = np.array([s.argmax() for s in sc]) == lab
            okn = np.array([(s / np.array(it["chars"])).argmax() for s, it in zip(sc, items)]) == lab
            res[task] = {"ok": ok.astype(int).tolist(), "okn": okn.astype(int).tolist(), "acc": float(ok.mean()), "acc_norm": float(okn.mean())}
            print(args.name, task, "acc", round(ok.mean(), 4), "acc_norm", round(okn.mean(), 4), flush=True)
        R = json.load(open(rp)) if os.path.exists(rp) else {}
        R[args.name] = res
        json.dump(R, open(rp, "w"))


# ---------------------------------------------------------------- table

METRIC = {"hs": "okn", "arc_e": "okn", "arc_c": "okn", "piqa": "okn", "wino": "ok"}


def table(args):
    R = json.load(open(os.path.join(args.out, "res.json")))
    rng = np.random.default_rng(0)
    cols = [t for t in TASKS if t != "ppl"]
    print("| Method | Bits/weight | wikitext-2 PPL | " + " | ".join(cols) + " | avg |")
    print("|---" * (4 + len(cols)) + "|")
    for k, v in sorted(R.items(), key=lambda kv: -kv[1]["bpw"]):
        accs = [100 * np.mean(v[t][METRIC[t]][: args.items]) if t in v else None for t in cols]
        cells = [f"{x:.1f}" if x is not None else "-" for x in accs]
        avg = f"{np.mean(accs):.1f}" if None not in accs else "-"
        ppl = f"{np.exp(np.sum(v['ppl']['nll'][: args.chunks]) / (HALF * len(v['ppl']['nll'][: args.chunks]))):.3f}" if "ppl" in v else "-"
        print(f"| {k} | {v['bpw']:.2f} | {ppl} | " + " | ".join(cells) + f" | {avg} |")

    for pair in [p for p in (args.pairs or "").split(";") if p]:
        a, b = pair.split("|")
        A, B = R[a], R[b]
        x, y = np.array(A["ppl"]["nll"][: args.chunks]), np.array(B["ppl"]["nll"][: args.chunks])
        n = len(x)
        d = [np.exp((x[i].sum() - y[i].sum()) / (HALF * n)) - 1 for i in (rng.integers(0, n, n) for _ in range(10000))]
        lo, hi = np.percentile(d, [2.5, 97.5])
        line = f"{a} vs {b}: PPL {100 * (np.exp((x.sum() - y.sum()) / (HALF * n)) - 1):+.2f}% [{100 * lo:+.2f}, {100 * hi:+.2f}]"
        # all multiple-choice items pooled, paired bootstrap over items
        u = np.concatenate([A[t][METRIC[t]][: args.items] for t in cols if t in A and t in B])
        w = np.concatenate([B[t][METRIC[t]][: args.items] for t in cols if t in A and t in B])
        m = len(u)
        dd = [(u[i] - w[i]).mean() for i in (rng.integers(0, m, m) for _ in range(10000))]
        lo, hi = np.percentile(dd, [2.5, 97.5])
        line += f"; all tasks pooled ({m} items) {100 * (u - w).mean():+.2f} pts [{100 * lo:+.2f}, {100 * hi:+.2f}]"
        print(line)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["calib", "prep", "run", "table"])
    p.add_argument("model_dir", nargs="?")
    p.add_argument("--out", required=True)
    p.add_argument("--data")
    p.add_argument("--extra", help="folder with the ARC, PIQA and Winogrande parquet files (prep)")
    p.add_argument("--wiki-train")
    p.add_argument("--code")
    p.add_argument("--name")
    p.add_argument("--table")
    p.add_argument("--gguf-f32")
    p.add_argument("--gguf")
    p.add_argument("--kind", choices=["ik", "llama"], default="llama")
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--pairs")
    p.add_argument("--items", type=int, default=500, help="first N items of each multiple-choice task")
    p.add_argument("--chunks", type=int, default=128, help="first N chunks of wikitext-2 test")
    args = p.parse_args()
    {"calib": calib, "prep": prep, "run": run, "table": table}[args.command](args)


if __name__ == "__main__":
    main()
