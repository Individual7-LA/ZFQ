"""
zfq quantizer.

For each linear weight W (rows = outputs, cols = inputs):
  1. Column gains g = E[x^2] ** 0.25 from calibration activations, normalized to mean square 1.
     Columns that see bigger inputs get finer steps.
  2. One step per row: step = k * rms(row of W * g). k is found by bisection so the
     plain-rounded codes hit a target entropy t (bits per weight before Huffman).
  3. GPTQ rounding with the calibration Hessian H = X^T X.
  4. Codes -7..7 are Huffman coded, bigger codes go to a per-matrix escape table.

Every matrix uses the same target t. That one number sets the file size.

  python3 -m zfq.quantize stats    MODEL_DIR --tokens calib.bin --out stats.npz
  python3 -m zfq.quantize quantize MODEL_DIR --stats stats.npz --target 3.25 --out zfq_t3.25.npz
"""

import argparse
import gc
import time

import numpy as np

from .huffman import is_escape, lengths_for_codes, matrix_bits, to_symbols, NUM_SYMBOLS
from .model import LINEAR_NAMES, all_linear_names, forward
from .weights import load_hf


CONTEXT = 128            # tokens per calibration sequence
NUM_CALIBRATION = 32     # sequences used for the statistics
BATCH = 4

# Linears that read the same input share one Hessian.
HESSIAN_GROUP = {
    "q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in",
    "gate_proj": "mlp_in", "up_proj": "mlp_in",
    "o_proj": "o", "down_proj": "down",
}
GROUP_OWNERS = ("q_proj", "gate_proj", "o_proj", "down_proj")


def hessian_key(name):
    parts = name.split(".")
    return parts[2] + HESSIAN_GROUP[parts[-2]]


# ---------------------------------------------------------------- statistics

def collect_stats(model_dir, token_file):
    """Run the unquantized model over the calibration text and add up X^T X for every linear input."""
    import jax
    import jax.numpy as jnp

    tensors, config = load_hf(model_dir)
    names = all_linear_names(config)
    params = {k: jnp.array(v) for k, v in tensors.items() if k.startswith("model.")}
    tensors.clear()
    gc.collect()

    tokens = np.fromfile(token_file, np.int32)
    sequences = tokens[: (tokens.size // CONTEXT) * CONTEXT].reshape(-1, CONTEXT)[:NUM_CALIBRATION]
    get_inputs = jax.jit(lambda p, t: forward(p, config, t, capture_inputs=True)[1])

    hessians, num_rows = {}, 0
    start = time.time()
    for b in range(0, len(sequences), BATCH):
        inputs = get_inputs(params, jnp.array(sequences[b:b + BATCH]))
        for name in names:
            if not name.endswith(tuple(owner + ".weight" for owner in GROUP_OWNERS)):
                continue
            x = np.asarray(inputs[name], np.float32).reshape(-1, params[name].shape[1])
            key = hessian_key(name)
            hessians[key] = hessians.get(key, 0) + x.T @ x
        num_rows += x.shape[0]
        del inputs
        print(f"batch {b} {time.time() - start:.0f}s", flush=True)

    return {"n": num_rows, **{"H:" + k: v.astype(np.float32) for k, v in hessians.items()}}


# ---------------------------------------------------------------- one matrix

def rounded_entropy(scaled):
    """Entropy (bits) of the rounded codes, plus 32 bits for every value that would escape."""
    symbols = to_symbols(np.rint(scaled).astype(np.int64)).ravel()
    p = np.bincount(symbols, minlength=NUM_SYMBOLS) / symbols.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum()) + 32.0 * np.mean(np.abs(scaled) > 7.5)


def find_step_scale(scaled_weights, row_rms, target):
    """Bisection on k so that rounding W*g / (k * rms) gives about `target` bits per weight."""
    low, high = 0.02, 8.0
    rows = np.random.default_rng(0).choice(scaled_weights.shape[0], min(512, scaled_weights.shape[0]), replace=False)
    sample, sample_rms = scaled_weights[rows], row_rms[rows, None]
    for _ in range(30):
        k = (low * high) ** 0.5
        if rounded_entropy(sample / (k * sample_rms)) < target:
            high = k
        else:
            low = k
    return (low * high) ** 0.5


def gptq_round(weights, hessian, step, block=128, damp=0.01):
    """GPTQ: round one column at a time and push the rounding error onto the columns not done yet."""
    rows, cols = weights.shape
    weights = weights.astype(np.float64).copy()
    hessian = hessian.copy()

    dead = np.diag(hessian) == 0
    hessian[dead, dead] = 1
    weights[:, dead] = 0
    hessian += damp * np.mean(np.diag(hessian)) * np.eye(cols)
    upper = np.linalg.cholesky(np.linalg.inv(hessian)).T

    codes = np.zeros((rows, cols), np.int64)
    step = step.astype(np.float64)
    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        block_weights = weights[:, i1:i2].copy()
        block_errors = np.zeros_like(block_weights)
        block_upper = upper[i1:i2, i1:i2]

        for i in range(i2 - i1):
            column = block_weights[:, i]
            diagonal = block_upper[i, i]
            q = np.rint(column / step).astype(np.int64)
            codes[:, i1 + i] = q
            error = (column - q * step) / diagonal
            block_weights[:, i:] -= np.outer(error, block_upper[i, i:])
            block_errors[:, i] = error

        weights[:, i2:] -= block_errors @ upper[i1:i2, i2:]
    return codes


def quantize_matrix(weight, hessian, num_rows, target):
    """Returns codes, per-row step, per-column gain, Huffman lengths and the size in bits."""
    weight = weight.astype(np.float64)
    mean_square_input = np.diag(hessian) / num_rows

    gain = np.maximum(mean_square_input, 1e-12) ** 0.25
    gain = gain / np.sqrt(np.mean(gain * gain))
    scaled = weight * gain
    row_rms = np.sqrt(np.mean(scaled * scaled, 1)) + 1e-12
    step = find_step_scale(scaled, row_rms, target) * row_rms

    codes = gptq_round(scaled, hessian / np.outer(gain, gain), step)
    lengths = lengths_for_codes(codes)
    codes = np.clip(codes, -32768, 32767).astype(np.int16)
    if np.abs(codes).max() < 128:
        codes = codes.astype(np.int8)

    return {
        "codes": codes,
        "step": step.astype(np.float32),
        "gain": gain.astype(np.float32),
        "lengths": lengths,
        "bits": matrix_bits(codes, lengths),
    }


def dequantize(codes, step, gain):
    return codes * step[:, None] / gain[None, :]


# ---------------------------------------------------------------- whole model

def quantize_model(model_dir, stats_file, target):
    tensors, config = load_hf(model_dir)
    names = all_linear_names(config)
    stats = np.load(stats_file)
    num_rows = int(stats["n"])

    table, total_bits, total_weights = {}, 0.0, 0
    start = time.time()
    for i, name in enumerate(names):
        hessian = stats["H:" + hessian_key(name)].astype(np.float64)
        result = quantize_matrix(tensors[name], hessian, num_rows, target)
        for key, value in result.items():
            table[name + ":" + key] = value
        total_bits += result["bits"]
        total_weights += tensors[name].size
        if i % len(LINEAR_NAMES) == 0:
            print(f"layer {i // len(LINEAR_NAMES)} {time.time() - start:.0f}s", flush=True)

    table["target"] = np.float64(target)
    table["bits_per_weight"] = np.float64(total_bits / total_weights)
    print(f"target {target}: {total_bits / total_weights:.4f} bits per weight (linears)", flush=True)
    return table


def load_table(path, names):
    """Dequantized linears from a saved table, plus the bits per weight."""
    table = np.load(path)
    weights = {name: dequantize(table[name + ":codes"], table[name + ":step"], table[name + ":gain"]).astype(np.float32) for name in names}
    return weights, float(table["bits_per_weight"])


def main():
    parser = argparse.ArgumentParser(description="zfq quantizer")
    parser.add_argument("command", choices=["stats", "quantize"])
    parser.add_argument("model_dir")
    parser.add_argument("--tokens", help="calibration tokens, int32 .bin (stats)")
    parser.add_argument("--stats", help="stats .npz from the stats command (quantize)")
    parser.add_argument("--target", type=float, help="entropy target t; the same for every matrix (quantize)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.command == "stats":
        np.savez(args.out, **collect_stats(args.model_dir, args.tokens))
    else:
        np.savez(args.out, **quantize_model(args.model_dir, args.stats, args.target))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
