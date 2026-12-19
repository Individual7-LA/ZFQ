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
all methods. All quantizers use the same calibration text (`data/calib_clean.bin`: 16 wikitext-2 train + 16 C++
sequences of 128 tokens, sharing nothing with any test text). ik_llama.cpp and llama.cpp get an imatrix computed from
that same text. Each zfq size was picked to land just under its rival's size, never over.

| Method | Bits/weight (linears) | wikitext-2 PPL | HellaSwag | ARC-Easy | ARC-Challenge | PIQA | Winogrande | Avg |
|---|---|---|---|---|---|---|---|---|
| BF16 (unquantized) | 16.00 | 22.002 | 47.8 | 56.4 | 32.8 | 69.4 | 55.8 | 52.4 |
| llama.cpp IQ4_XS | 4.25 | 23.771 | 48.4 | 56.2 | 32.2 | 68.0 | 55.0 | 52.0 |
| zfq t6.4 | 4.24 | 22.785 | 45.8 | 55.0 | 30.4 | 68.6 | 57.8 | 51.5 |
| ik_llama.cpp IQ4_KT | 4.06 | 23.248 | 47.8 | 51.4 | 30.8 | 68.2 | 53.6 | 50.4 |
| zfq t5.38 | 4.05 | 23.131 | 48.6 | 55.2 | 30.0 | 69.8 | 54.0 | 51.5 |
| ik_llama.cpp IQ3_KS | 3.27 | 29.150 | 46.2 | 48.8 | 29.4 | 63.4 | 54.2 | 48.4 |
| zfq t3.25 | 3.26 | 25.449 | 48.0 | 51.2 | 29.2 | 66.2 | 53.4 | 49.6 |
| llama.cpp IQ3_XXS | 3.01 | 41.900 | 45.8 | 44.2 | 27.8 | 62.0 | 51.2 | 46.2 |
| zfq t2.92 | 3.01 | 27.072 | 44.2 | 47.2 | 27.2 | 65.2 | 54.4 | 47.6 |
| ik_llama.cpp IQ2_KL | 2.81 | 38.447 | 44.8 | 39.6 | 21.8 | 62.0 | 49.4 | 43.5 |
| zfq t2.69 | 2.80 | 30.403 | 46.4 | 43.0 | 26.4 | 60.6 | 55.2 | 46.3 |

Task scores are acc_norm (Winogrande: acc), in percent. Differences at about the same size, with 95% paired bootstrap
ranges (over chunks for perplexity, over all 2,500 task items pooled for the scores):

- zfq t2.69 vs ik IQ2_KL: perplexity -20.9% [-22.4, -19.4], tasks +2.8 points [+0.9, +4.7]
- zfq t3.25 vs ik IQ3_KS: perplexity -12.7% [-13.8, -11.7], tasks +1.2 points [-0.5, +2.9]
- zfq t5.38 vs ik IQ4_KT: perplexity -0.5% [-1.2, +0.2], tasks +1.2 points [-0.2, +2.5], a tie
- zfq t2.92 vs llama.cpp IQ3_XXS: perplexity -35.4% [-36.8, -33.9], tasks +1.4 points [-0.4, +3.3]
- zfq t6.4 vs llama.cpp IQ4_XS: perplexity -4.2% [-4.8, -3.5], tasks -0.4 points [-1.8, +0.9]

So zfq has clearly lower perplexity than ik_llama.cpp at 2.8 and 3.3 bits and than llama.cpp at 3 and 4.25 bits, and
ties ik_llama.cpp at 4 bits. On the five tasks only the 2.8-bit lead is outside the noise.

`results/` has the raw numbers (`res.json`: per-chunk NLL and per-item answers for every method) and the table.
`results/round1/` has the earlier round, whose calibration text included the start of the wikitext-2 test split.

Things to know before quoting these numbers:

- One model only (Qwen3-0.6B). Nothing bigger has been tested yet.
- The quantized weights are dequantized and run in the same evaluator, so this compares quantizers, not engines.
- Bits are counted on the 7 linears per layer only. For zfq that is the real Huffman size plus the escape tables and the
  per-row and per-column scales. For the GGUF methods it is the bytes of those tensors in the file.
- Subsets, to fit a 4-core machine: the first 128 of the 583 wikitext-2 test chunks of 512 tokens (llama.cpp style:
  each chunk scores its second half), and the first 500 items of each task (HellaSwag validation, ARC test, PIQA
  validation, Winogrande-xl validation), scored like lm-eval-harness.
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

Run from the repository root. `data/calib_clean.bin` is already included; `zfq.tasks calib` rebuilds it from the
wikitext-2 train parquet and a llama.cpp checkout (it depends on the llama.cpp source files, so a newer checkout gives
slightly different text). For the tasks, put `arc_e.parquet` and `arc_c.parquet` (allenai/ai2_arc, test),
`piqa.parquet` (baber/piqa, validation) and `wino.parquet` (allenai/winogrande, winogrande_xl validation) in one
folder, TASKS below.

```
# calibration statistics (the 32 sequences of data/calib_clean.bin)
python3 -m zfq.quantize stats Qwen3-0.6B --tokens data/calib_clean.bin --out stats.npz

# quantize at the sizes in the table
for t in 2.69 2.92 3.25 5.38 6.4; do
  python3 -m zfq.quantize quantize Qwen3-0.6B --stats stats.npz --target $t --out zfq_t$t.npz
done

# benchmarks
python3 -m zfq.tasks prep Qwen3-0.6B --data DATA --extra TASKS --out bench
python3 -m zfq.tasks run Qwen3-0.6B --out bench --name "BF16 (unquantized)"
python3 -m zfq.tasks run Qwen3-0.6B --out bench --name "zfq t3.25" --table zfq_t3.25.npz
```

The statistics depend slightly on how JAX compiles the forward pass (float rounding, about 1 part in a
million), so expect the last digit or two to move. Run on the table's exact statistics, the code gives the table's
numbers exactly.

The GGUF rivals, with the same calibration text (ik_llama.cpp and llama.cpp built from source, `Qwen3-0.6B-BF16.gguf`
a BF16 GGUF of the same model):

```
python3 -c "import numpy as np; from tokenizers import Tokenizer
t = Tokenizer.from_file('Qwen3-0.6B/tokenizer.json')
s = np.fromfile('data/calib_clean.bin', np.int32).reshape(-1, 128)
open('calib_clean.txt', 'w').write('\n'.join(t.decode(list(map(int, r))) for r in s))"

ik_llama.cpp/build/bin/llama-imatrix -m Qwen3-0.6B-BF16.gguf -f calib_clean.txt -c 128 -t 4 -o imatrix.dat

# ik_llama.cpp types (IQ2_KL, IQ3_KS, IQ4_KT): quantize, then convert to F32 so Python can read them
ik_llama.cpp/build/bin/llama-quantize --imatrix imatrix.dat Qwen3-0.6B-BF16.gguf ik-IQ3_KS.gguf IQ3_KS 4
ik_llama.cpp/build/bin/llama-quantize --allow-requantize ik-IQ3_KS.gguf ik-IQ3_KS-f32.gguf F32 4
python3 -m zfq.tasks run Qwen3-0.6B --out bench --name "ik_llama.cpp IQ3_KS" --gguf-f32 ik-IQ3_KS-f32.gguf --gguf ik-IQ3_KS.gguf --kind ik

# llama.cpp types (IQ3_XXS, IQ4_XS): the gguf package reads them directly
llama.cpp/build/bin/llama-quantize --imatrix imatrix.dat Qwen3-0.6B-BF16.gguf IQ4_XS.gguf IQ4_XS 4
python3 -m zfq.tasks run Qwen3-0.6B --out bench --name "llama.cpp IQ4_XS" --gguf-f32 IQ4_XS.gguf --gguf IQ4_XS.gguf --kind llama

# the table and the paired confidence intervals
python3 -m zfq.tasks table --out bench --pairs "zfq t3.25|ik_llama.cpp IQ3_KS;zfq t6.4|llama.cpp IQ4_XS"
```

An F32 copy of a 0.6B model is about 2.4 GB, so delete each one after its run. One method takes about 30 minutes on
4 CPU cores. The earlier round (`data/mix.bin`, `zfq.bench`, results in `results/round1/`) runs the same way with
`zfq.bench` and `--first-chunk 4`.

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
- `zfq/tasks.py`: perplexity and five multiple-choice tasks with one evaluator for every method, and the clean calibration file
- `zfq/bench.py`: the earlier round (perplexity and HellaSwag)
- `zfq/calib.py`: builds the earlier calibration file (`data/mix.bin`)
- `zfq/write_zq2.py`: writes .zq2 files for the engine
- `zfq/model.py`, `zfq/weights.py`: Qwen3 forward pass in JAX, safetensors and GGUF loading
- `engine/zfq2.c`: CPU engine (AVX2 or AVX-512, OpenMP)
- `docs/`: project page (GitHub Pages can serve it from this folder)
- `results/`: benchmark numbers
