# zfq

zfq is a weight quantizer for LLMs that stores its codes with Huffman coding instead of a fixed number of bits.
Because the file is entropy coded, you pick a target size with one number (`--target`, bits of entropy per weight)
and every matrix gets the same target. A small C engine (`engine/zfq2.c`) runs the files on CPU and decodes the
codes on the fly.

How a matrix is quantized:

1. Column gains from calibration activations, `g = E[x^2] ** 0.25`. Inputs that carry more energy get finer steps.
2. One step size per row, `step = k * rms(row)`, with `k` found by bisection so the rounded codes hit the target entropy.
3. GPTQ rounding with the calibration Hessian.
4. Codes -7..7 are Huffman coded (max code length 11). Anything bigger goes to a small per-matrix escape table.

## Results

Qwen3-0.6B, everything run through one evaluator: the same JAX forward pass for every method, with only the 7 linear
weights per layer swapped for each method's dequantized weights. The embedding, output layer and norms stay at BF16 for
all methods. All quantizers use the same calibration text (`data/mix.bin`, 16 wikitext + 16 C++ sequences of 128 tokens).
ik_llama.cpp and llama.cpp get an imatrix computed from that same text.

| Method | Bits/weight (linears) | wikitext-2 PPL | HellaSwag acc_norm |
|---|---|---|---|
| BF16 (unquantized) | 16.00 | 21.936 | 47.0% |
| llama.cpp IQ4_XS | 4.25 | 23.653 | 46.0% |
| ik_llama.cpp IQ4_KT | 4.06 | 23.009 | 43.0% |
| zfq t5.0 | 3.96 | 23.129 | 45.0% |
| ik_llama.cpp IQ3_KS | 3.27 | 29.333 | 42.5% |
| zfq t3.25 | 3.26 | 25.827 | 44.5% |
| llama.cpp IQ3_XXS | 3.01 | 40.382 | 46.0% |
| zfq t2.75 | 2.85 | 31.671 | 41.5% |
| ik_llama.cpp IQ2_KL | 2.81 | 38.388 | 42.0% |

Perplexity differences at about the same size (95% paired bootstrap over chunks):

- zfq t2.75 vs ik IQ2_KL: -17.5% [-19.5, -15.4]
- zfq t3.25 vs ik IQ3_KS: -12.0% [-13.7, -10.3]
- zfq t5.0 vs ik IQ4_KT: +0.5% [-0.6, +1.7], a tie
- zfq t5.0 vs llama.cpp IQ4_XS: -2.2% [-3.3, -1.1]
- zfq t3.25 vs llama.cpp IQ3_XXS: -36.0% [-37.9, -34.1]

Every HellaSwag difference is inside the noise (200 tasks, CIs about ±5 points).

`results/` has the raw numbers (`res.json`: per-chunk NLL and per-task HellaSwag answers for every method) and the table.

Things to know before quoting these numbers:

- One model only (Qwen3-0.6B). Nothing bigger has been tested yet.
- The quantized weights are dequantized and run in the same evaluator, so this compares quantizers, not engines.
- Bits are counted on the 7 linears per layer only. For zfq that is the real Huffman size plus the escape tables and the
  per-row and per-column scales. For the GGUF methods it is the bytes of those tensors in the file.
- The calibration mix uses wikitext-2 test tokens 0..2047, so perplexity skips those and scores 64 chunks of 512 tokens
  starting at chunk 4 (llama.cpp style: each chunk scores its second half).
- HellaSwag is the first 200 validation tasks, lm-eval-harness preprocessing.
- Speed has only been measured on a 4-core cloud VM, not on a laptop.

## Install

```
pip install -r requirements.txt
cd engine && gcc -O3 -march=native -fopenmp -o zfq2 zfq2.c -lm
```

Get the model (for example `huggingface-cli download Qwen/Qwen3-0.6B --local-dir Qwen3-0.6B`), plus the
wikitext-2-raw-v1 test parquet from `Salesforce/wikitext` and the HellaSwag validation parquet from `Rowan/hellaswag`
into one data folder.

## Reproduce

Run from the repository root. `data/mix.bin` is already included; `zfq.calib` rebuilds it from wikitext-2 and a
llama.cpp checkout (it depends on the llama.cpp source files, so a newer checkout gives slightly different text).

```
# calibration statistics (32 sequences of data/mix.bin)
python3 -m zfq.quantize stats Qwen3-0.6B --tokens data/mix.bin --out stats.npz

# quantize at the three sizes in the table
for t in 2.75 3.25 5.0; do
  python3 -m zfq.quantize quantize Qwen3-0.6B --stats stats.npz --target $t --out zfq_t$t.npz
done

# benchmarks
python3 -m zfq.bench prep Qwen3-0.6B --data DATA --out bench
python3 -m zfq.bench run Qwen3-0.6B --out bench --name "BF16 (unquantized)" --hellaswag 200
python3 -m zfq.bench run Qwen3-0.6B --out bench --name "zfq t3.25" --table zfq_t3.25.npz --hellaswag 200
```

The statistics depend slightly on how JAX compiles the forward pass (float rounding, about 1 part in a
million), so expect the last digit or two to move: running these steps from this zip gave PPL 25.834 for zfq t3.25,
against 25.827 in the table. Run on the table's exact statistics, the code gives the table's numbers exactly.

The GGUF rivals, with the same calibration text (ik_llama.cpp and llama.cpp built from source, `Qwen3-0.6B-BF16.gguf`
a BF16 GGUF of the same model):

```
python3 -c "import numpy as np; from tokenizers import Tokenizer
t = Tokenizer.from_file('Qwen3-0.6B/tokenizer.json')
s = np.fromfile('data/mix.bin', np.int32).reshape(-1, 128)[:32]
open('calib_mix.txt', 'w').write('\n'.join(t.decode(list(map(int, r))) for r in s))"

ik_llama.cpp/build/bin/llama-imatrix -m Qwen3-0.6B-BF16.gguf -f calib_mix.txt -c 128 -t 4 -o imatrix_mix.dat

# ik_llama.cpp types (IQ2_KL, IQ3_KS, IQ4_KT): quantize, then convert to F32 so Python can read them
ik_llama.cpp/build/bin/llama-quantize --imatrix imatrix_mix.dat Qwen3-0.6B-BF16.gguf ik-IQ3_KS.gguf IQ3_KS 4
ik_llama.cpp/build/bin/llama-quantize --allow-requantize ik-IQ3_KS.gguf ik-IQ3_KS-f32.gguf F32 4
python3 -m zfq.bench run Qwen3-0.6B --out bench --name "ik_llama.cpp IQ3_KS" --gguf-f32 ik-IQ3_KS-f32.gguf --gguf ik-IQ3_KS.gguf --kind ik --hellaswag 200

# llama.cpp types (IQ3_XXS, IQ4_XS): the gguf package reads them directly
llama.cpp/build/bin/llama-quantize --imatrix imatrix_mix.dat Qwen3-0.6B-BF16.gguf IQ4_XS.gguf IQ4_XS 4
python3 -m zfq.bench run Qwen3-0.6B --out bench --name "llama.cpp IQ4_XS" --gguf-f32 IQ4_XS.gguf --gguf IQ4_XS.gguf --kind llama --hellaswag 200

# the table and the paired confidence intervals
python3 -m zfq.bench table --out bench --pairs "zfq t3.25|ik_llama.cpp IQ3_KS;zfq t5.0|llama.cpp IQ4_XS"
```

An F32 copy of a 0.6B model is about 2.4 GB, so delete each one after its run.

## Running a zfq file

```
python3 -m zfq.write_zq2 Qwen3-0.6B zfq_t3.25.npz qwen3-0.6b-t3.25.zq2 --embed-bits 4.0
engine/zfq2 qwen3-0.6b-t3.25.zq2 --bench 128,64,3
engine/zfq2 qwen3-0.6b-t3.25.zq2 --gen prompt_tokens.bin 64
```

The engine takes and prints token ids (int32 files). In the .zq2 file the tied embedding / output layer is also
quantized (round to nearest at `--embed-bits`), unlike in the benchmark table above.

Engine options: `-t THREADS`, `--tier zd|i4|auto|stream` (`zd` keeps the Huffman codes in memory and decodes them
for every token, lowest RAM; `i4` unpacks them once to 4-bit, faster), `--ppl tokens.bin CTX`, `--dequant out.f16`.

## Files

- `zfq/quantize.py`: calibration statistics and the quantizer
- `zfq/huffman.py`: length-limited Huffman code lengths and the exact size count
- `zfq/bench.py`: perplexity and HellaSwag with one evaluator for every method
- `zfq/calib.py`: builds the mixed calibration file
- `zfq/write_zq2.py`: writes .zq2 files for the engine
- `zfq/model.py`, `zfq/weights.py`: Qwen3 forward pass in JAX, safetensors and GGUF loading
- `engine/zfq2.c`: CPU engine (AVX2 + OpenMP)
- `site/`: project page
- `results/`: benchmark numbers
