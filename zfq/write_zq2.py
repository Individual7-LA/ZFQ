"""
Write a .zq2 file for the C engine (engine/zfq2.c) from a zfq table.

  python3 -m zfq.write_zq2 MODEL_DIR zfq_t3.25.npz model.zq2 --embed-bits 4.0

Every weight matrix is stored as:
  - 16 Huffman code lengths (symbol 0 = escape, symbols 1..15 = codes -7..7),
  - one step per row and one inverse gain per column (float32),
  - escaped values (|code| > 7) as sign + Exp-Golomb, in the order the decoder meets them,
  - the Huffman bitstream, in groups of 8 rows that each start on a byte.

The tied embedding (also the output layer) is rounded to nearest with one step per row,
at --embed-bits bits of entropy. It is not part of the benchmark tables, which keep it at BF16.
"""

import argparse
import os
import struct
import sys

import numpy as np

from .huffman import NUM_SYMBOLS, code_lengths, is_escape, to_symbols
from .model import all_linear_names
from .quantize import find_step_scale
from .weights import load_hf


ROWS_PER_GROUP = 8
EMBEDDING = "model.embed_tokens.weight"


# ---------------------------------------------------------------- bit packing

def canonical_codes(lengths):
    """Canonical Huffman codes, bit-reversed so the decoder can read them LSB first."""
    order = sorted(range(NUM_SYMBOLS), key=lambda s: (lengths[s], s))
    code, previous_length = 0, 0
    codes = np.zeros(NUM_SYMBOLS, np.uint32)
    for symbol in order:
        length = int(lengths[symbol])
        code <<= length - previous_length
        previous_length = length
        codes[symbol] = int(format(code, f"0{length}b")[::-1], 2)
        code += 1
    return codes


def pack_rows(codes, lengths, huffman_codes):
    """Returns the bit count of every row (u16) and the packed bitstream."""
    rows, cols = codes.shape
    assert rows % ROWS_PER_GROUP == 0
    symbols = to_symbols(codes).astype(np.int64)
    row_bits = lengths[symbols].sum(1).astype(np.int64)
    assert row_bits.max() < 65536

    chunks = []
    for start in range(0, rows, 4096):
        block = symbols[start:start + 4096]
        bit_lengths = lengths[block].astype(np.int64)
        values = huffman_codes[block].astype(np.int64)
        num_groups = block.shape[0] // ROWS_PER_GROUP

        group_lengths = bit_lengths.reshape(num_groups, ROWS_PER_GROUP * cols)
        group_bits = group_lengths.sum(1)
        padded = (group_bits + 7) // 8 * 8
        group_start = np.concatenate([[0], np.cumsum(padded)[:-1]])
        symbol_start = (np.cumsum(group_lengths, 1) - group_lengths + group_start[:, None]).ravel()
        flat_lengths, flat_values = group_lengths.ravel(), values.ravel()

        bits = np.zeros(int(padded.sum()), np.uint8)
        for b in range(int(bit_lengths.max())):
            on = (flat_lengths > b) & (((flat_values >> b) & 1) == 1)
            bits[symbol_start[on] + b] = 1
        chunks.append(np.packbits(bits, bitorder="little").tobytes())

    return row_bits.astype(np.uint16), b"".join(chunks)


def escape_stream(values):
    """Escaped values as sign + Exp-Golomb-k of |v| - 8, with the k that makes the stream smallest."""
    magnitude = np.abs(values.astype(np.int64)) - 8
    if magnitude.size:
        cost = lambda k: int(np.sum(2 * np.floor(np.log2((magnitude >> k) + 1)).astype(np.int64) + 1 + k))
        k = min(range(8), key=cost)
    else:
        k = 0

    bits = []
    for value, m in zip(values.tolist(), magnitude.tolist()):
        bits.append(1 if value < 0 else 0)
        x = m + (1 << k)
        n = x.bit_length() - 1
        bits += [0] * (n - k)
        bits += [(x >> i) & 1 for i in range(n, -1, -1)]
    stream = np.packbits(np.array(bits, np.uint8), bitorder="little").tobytes() + b"\0" * 8
    return stream, k


def matrix_blob(codes, step, inverse_gain):
    rows, cols = codes.shape
    codes = codes.astype(np.int16)
    escaped = is_escape(codes)
    escape_values = codes.ravel()[np.flatnonzero(escaped)].astype(np.int16)

    counts = np.bincount(to_symbols(codes).ravel(), minlength=NUM_SYMBOLS).astype(np.float64)
    lengths = code_lengths(counts / counts.sum()).astype(np.uint8)
    row_bits, bitstream = pack_rows(codes, lengths, canonical_codes(lengths))
    escapes, k = escape_stream(escape_values)

    header = struct.pack("<ii", rows, cols) + lengths.tobytes() + struct.pack("<ii", int(escaped.sum()), 1 | (k << 8))
    body = step.astype("<f4").tobytes() + inverse_gain.astype("<f4").tobytes() + struct.pack("<I", len(escapes)) + escapes
    body += b"\0" * (-(len(header) + len(body)) % 8)
    body += row_bits.tobytes()
    body += b"\0" * (-(len(header) + len(body)) % 8)
    return header + body + bitstream + b"\0" * 16


# ---------------------------------------------------------------- file

def write_file(path, config, norms, blobs, tied):
    """64-byte header, all norms (f32), a table of (offset, size, kind) and the blobs, each 64-byte aligned."""
    shape = (config["hidden_size"], config["num_hidden_layers"], config["num_attention_heads"],
             config["num_key_value_heads"], config["head_dim"], config["intermediate_size"], config["vocab_size"])
    header = b"ZQ2\0" + struct.pack("<I", 1) + struct.pack("<8i", *shape, int(tied))
    header += struct.pack("<2f", config["rms_norm_eps"], config.get("rope_theta", 1e6)) + struct.pack("<i", len(blobs))
    header += b"\0" * (64 - len(header))

    norm_bytes = norms.astype("<f4").tobytes()
    offset = 64 + len(norm_bytes) + 24 * len(blobs)
    offset += -offset % 64
    table, offsets = b"", []
    for kind, blob in blobs:
        table += struct.pack("<QQQ", offset, len(blob), kind)
        offsets.append(offset)
        offset += len(blob)
        offset += -offset % 64

    with open(path, "wb") as f:
        f.write(header + norm_bytes + table)
        position = 64 + len(norm_bytes) + len(table)
        for (kind, blob), start in zip(blobs, offsets):
            f.write(b"\0" * (start - position))
            f.write(blob)
            position = start + len(blob)


def all_norms(tensors, config):
    norms = []
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}."
        norms += [tensors[prefix + "input_layernorm.weight"], tensors[prefix + "self_attn.q_norm.weight"],
                  tensors[prefix + "self_attn.k_norm.weight"], tensors[prefix + "post_attention_layernorm.weight"]]
    return np.concatenate(norms + [tensors["model.norm.weight"]])


def round_embedding(embedding, bits):
    embedding = embedding.astype(np.float64)
    row_rms = np.sqrt((embedding * embedding).mean(1)) + 1e-12
    step = find_step_scale(embedding, row_rms, bits) * row_rms
    codes = np.rint(embedding / step[:, None]).astype(np.int16)
    return codes, step.astype(np.float32), np.ones(embedding.shape[1], np.float32)


def write_model(model_dir, table_path, out, embed_bits):
    tensors, config = load_hf(model_dir)
    if not config.get("tie_word_embeddings", True):
        sys.exit("only models with a tied embedding / output layer are supported")
    table = np.load(table_path)

    blobs, escapes, total = [], 0, 0
    for name in all_linear_names(config):
        codes = table[name + ":codes"].astype(np.int16)
        gain = table[name + ":gain"]
        assert codes.shape == tensors[name].shape, name
        blobs.append((1, matrix_blob(codes, table[name + ":step"], (1 / gain).astype(np.float32))))
        escapes += int(is_escape(codes).sum())
        total += codes.size

    blobs.append((1, matrix_blob(*round_embedding(tensors[EMBEDDING], embed_bits))))
    write_file(out, config, all_norms(tensors, config), blobs, tied=True)
    print("wrote", out, f"{os.path.getsize(out) / 1e9:.4f} GB, escapes {100 * escapes / total:.3f}%")


def main():
    parser = argparse.ArgumentParser(description="write a .zq2 file for engine/zfq2.c")
    parser.add_argument("model_dir")
    parser.add_argument("table", help="zfq table .npz from zfq.quantize")
    parser.add_argument("out")
    parser.add_argument("--embed-bits", type=float, default=4.0)
    args = parser.parse_args()
    write_model(args.model_dir, args.table, args.out, args.embed_bits)


if __name__ == "__main__":
    main()
