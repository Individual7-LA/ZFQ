"""
Build the mixed calibration file used for every method in the benchmarks (zfq, ik_llama.cpp's imatrix, llama.cpp's imatrix).

  python3 -m zfq.calib MODEL_DIR --wiki DATA_DIR/wikitext-2-raw-v1/test-00000-of-00001.parquet --code LLAMA_CPP_DIR --out mix.bin

The first 32 sequences of 128 tokens alternate wikitext and C++ (llama.cpp's common/*.cpp and tools/*/*.cpp).
zfq uses only those 32. They are followed by 32 more wikitext sequences, which were the held-out set in our own tests.

Note: the wikitext part comes from the wikitext-2 TEST split (its first 2,048 tokens plus tokens 4,096..8,191).
That is why the perplexity benchmark starts at chunk 4 (token 2,048) and scores 64 chunks after it.
"""

import argparse
import glob
import os

import numpy as np


LENGTH = 128


def encode_files(tokenizer, files):
    text = "".join(open(f, errors="ignore").read() for f in sorted(files))
    return np.array(tokenizer.encode(text).ids, np.int32)


def build(model_dir, wiki_parquet, llama_cpp_dir):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))

    code_files = glob.glob(os.path.join(llama_cpp_dir, "common/*.cpp")) + glob.glob(os.path.join(llama_cpp_dir, "tools/*/*.cpp"))
    code = encode_files(tokenizer, code_files)
    code = code[: code.size // LENGTH * LENGTH].reshape(-1, LENGTH)
    code = code[np.linspace(0, len(code) - 1, 16).astype(int)]  # 16 sequences spread over all the files

    wiki_text = "".join(pq.read_table(wiki_parquet).column("text").to_pylist())
    wiki = np.array(tokenizer.encode(wiki_text).ids, np.int32)
    wiki = wiki[: wiki.size // LENGTH * LENGTH].reshape(-1, LENGTH)

    calibration = np.empty((32, LENGTH), np.int32)
    calibration[0::2] = wiki[:16]
    calibration[1::2] = code
    return np.concatenate([calibration, wiki[32:64]])


def main():
    parser = argparse.ArgumentParser(description="build the mixed wiki + C++ calibration file")
    parser.add_argument("model_dir")
    parser.add_argument("--wiki", required=True, help="wikitext-2-raw-v1 test parquet")
    parser.add_argument("--code", required=True, help="a llama.cpp source checkout")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    tokens = build(args.model_dir, args.wiki, args.code)
    tokens.tofile(args.out)
    print("wrote", args.out, tokens.shape)


if __name__ == "__main__":
    main()
