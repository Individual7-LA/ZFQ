"""
Huffman code lengths and bit counting for zfq codes.

Every weight is stored as a small integer code. Codes -7..7 get their own Huffman
symbol, and anything outside that range is an "escape": it is written as symbol 0
and its real value goes in a small per-matrix escape table.
"""

import heapq

import numpy as np


NUM_SYMBOLS = 16          # codes -7..7 plus the escape symbol
MAX_CODE_LENGTH = 11      # longest Huffman code we allow (keeps the decoder table small)
ESCAPE_SYMBOL = 0
ESCAPE_TABLE_ENTRY_BITS = 14   # each distinct escape value: 9-bit value + 5-bit code length
ROW_HEADER_BITS = 32           # one f32 step per row
COLUMN_HEADER_BITS = 32        # one f32 gain per column


def is_escape(codes):
    return (codes < -7) | (codes > 7)


def to_symbols(codes):
    """Codes -7..7 become symbols 1..15. Everything else becomes the escape symbol 0."""
    return np.where(is_escape(codes), ESCAPE_SYMBOL, codes + 8)


def code_lengths(probabilities, max_length=MAX_CODE_LENGTH):
    """Optimal length-limited Huffman code lengths, using package-merge."""
    sorted_leaves = sorted([(max(float(probabilities[i]), 1e-12), i) for i in range(NUM_SYMBOLS)])
    identity = np.eye(NUM_SYMBOLS, dtype=np.int32)
    leaves = [(weight, identity[symbol]) for weight, symbol in sorted_leaves]

    current = list(leaves)
    for _ in range(max_length - 1):
        packages = []
        for k in range(len(current) // 2):
            left, right = current[2 * k], current[2 * k + 1]
            packages.append((left[0] + right[0], left[1] + right[1]))

        merged = []
        i, j = 0, 0
        while i < NUM_SYMBOLS or j < len(packages):
            take_leaf = j >= len(packages) or (i < NUM_SYMBOLS and leaves[i][0] <= packages[j][0])
            if take_leaf:
                merged.append(leaves[i])
                i += 1
            else:
                merged.append(packages[j])
                j += 1
        current = merged

    return sum(counts for _, counts in current[: 2 * NUM_SYMBOLS - 2]).astype(np.int64)


def lengths_for_codes(codes):
    """Huffman code lengths fitted to how often each symbol appears in this matrix."""
    counts = np.bincount(to_symbols(codes).ravel(), minlength=NUM_SYMBOLS)
    return code_lengths(counts / counts.sum())


def huffman_total_bits(counts):
    """Total bits a plain Huffman code needs for symbols with these counts."""
    if len(counts) == 1:
        return float(counts[0])

    heap = [int(c) for c in counts]
    heapq.heapify(heap)
    total = 0
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        total += a + b
        heapq.heappush(heap, a + b)
    return float(total)


def matrix_bits(codes, lengths):
    """
    Size of one matrix in bits, the way the .zq2 file stores it:
    Huffman-coded symbols + escape table + one step per row + one gain per column.
    """
    codes = codes.astype(np.int64)
    symbol_counts = np.bincount(to_symbols(codes).ravel(), minlength=NUM_SYMBOLS)

    escape_values = codes[is_escape(codes)]
    escape_bits = 0.0
    if escape_values.size:
        _, value_counts = np.unique(escape_values, return_counts=True)
        escape_bits = huffman_total_bits(value_counts) + ESCAPE_TABLE_ENTRY_BITS * len(value_counts)

    rows, cols = codes.shape
    return float((symbol_counts * lengths).sum()) + escape_bits + ROW_HEADER_BITS * rows + COLUMN_HEADER_BITS * cols
