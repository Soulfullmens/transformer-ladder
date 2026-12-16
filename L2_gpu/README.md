# The whole layer on one GPU

Layer 1 put single matmuls on the T4. Here is the whole transformer layer (both LayerNorms, QKV, causal
attention, the output projection, the MLP and both residuals) in CUDA. It is checked against the same golden file
as the CPU versions and timed against PyTorch on the same input.

```bash
make gpu-layer     # on Colab/Kaggle with a T4: build, check, time, compare with PyTorch, plot
```

| Version | Matmuls | Attention | Between ops |
|---|---|---|---|
| `g0_fp32_simple` | 32×32 shared-memory tiles, then separate bias / GELU / residual passes | scores for all heads written to DRAM (48 MB at T = 1024), softmax in place, read back for P·V | FP32 |
| `g1_fp32_fused` | register tiles (8×8 per thread) with bias, GELU and residual fused into the epilogue | FlashAttention in FP32: one thread per query row, scores never leave registers | FP32 |
| `g2_fp16_tc` | FP16 tensor cores (WMMA), fused epilogue, FP32 accumulate | FlashAttention on tensor cores: S = QKᵀ and O += PV on tensor cores, online softmax in FP32 | FP16, with the residual stream in FP32 |
| `g3_fp16_flash2` | as g2 | g2's attention reworked for the three causes below: ~21 KB smem so 3 blocks fit per SM, O kept in tensor-core fragments across key tiles, heaviest query tiles launched first and fully masked key tiles skipped per warp | as g2 |
| `g4_fp16_gemm2` | double-buffered WMMA matmul (next k-tile prefetched into registers during the math), 128 × 64 block tiles, 64 × 32 per warp | as g3 | as g3 |
| `torch_*` | cuBLAS | `scaled_dot_product_attention` (memory-efficient kernel on sm_75) | eager, and `torch.compile` |

**How it is checked.** `make gpu-layer` first runs every version on a small input (T = 128) and compares *each op's
output* against a CPU reference (`ref.h`, itself tested against NumPy in `tests/`). A wrong kernel is named
directly. Then the full T = 1024 run checks the final output against the golden file with the same limits as the CPU
versions (max abs error < 1e-3 for FP32, < 5e-2 for FP16) and times every op with CUDA events (median of 30).

## Results (Colab Tesla T4, T = 1024; every op correct at T = 128 and the output correct at T = 1024)

![layer](../results/T4_layer.png)

Ours are from run 3 (`results/T4_layer_run3_log.txt`), all five versions in one session; earlier runs agreed within
about 5%. PyTorch is the fastest of three sessions, because `torch.compile` varied up to 2× between them (FP16: 0.80,
1.64 and 1.56 ms).

| Version | Time | vs g0 | Notes |
|---|---|---|---|
| g0_fp32_simple | 33.4 ms | 1× | attention alone is 17.3 ms: writing and re-reading 48 MB of scores |
| g1_fp32_fused | 6.27 ms | 5.3× | FlashAttention: attention 17.3 → 1.06 ms. Within 1.4× of PyTorch FP32 (4.48–5.23 ms) |
| g2_fp16_tc | 2.22 ms | 15× | matmuls at 9–14 TFLOP/s on tensor cores; attention 0.98 ms (44%) |
| g3_fp16_flash2 | 1.83 ms | 18× | attention reworked: 0.98 → 0.56 ms |
| **g4_fp16_gemm2** | **1.70 ms** | **19.7×** | matmuls reworked: 1.21 → 1.02 ms. 2.1× slower than `torch.compile` FP16 at its best (0.80 ms), 1.7× slower than eager FP16 in the same session (1.02 ms) |
| torch eager / compile FP32 | 4.73 / 4.48 ms | | cuBLAS SGEMM |
| torch eager / compile FP16 | 0.97 / 0.80 ms | | cuBLAS tensor cores + memory-efficient attention |
| CPU best (L2 v8, 4 cores, AMX) | 10.4 ms | | |

![per-op roofline](../results/T4_layer_roofline.png)

**What the profile says.** In g2, the four matmuls take 1.14 ms together, while **attention takes 0.94 ms (44%)** at
only 1.75 TFLOP/s, barely faster than the FP32 FlashAttention of g1. Tensor cores are not the limit there. The likely
causes, to measure next:

- **Occupancy.** Each block holds 40 KB of shared memory and 165 registers per thread, so a Turing SM (64 KB) fits one
  block: 4 warps per SM, too few to hide latency.
- **Causal imbalance.** The last query tile visits 16 key tiles, the first visits 1, and they are launched in that order.
- **Shared-memory round trips.** S and P·V go through shared memory every 64 keys, with warp syncs.

The LayerNorms sit on the bandwidth roof's slope, as expected for 1 FLOP/byte ops. The FP32 matmuls (2.4–3.5 TFLOP/s)
are the register-tiled kernel of the GEMM ladder; cuBLAS reaches about 6.4.

**g3: what the fix did.** `flash_wmma2` attacks all three: key tiles of 32 halve the shared memory (21 KB, 158
registers, no spills); P·V accumulates straight into the output fragments (the online-softmax rescale needs each
fragment element's row, which CUDA leaves unspecified, so the kernel discovers the mapping at start-up by loading a
matrix of row numbers); and the heaviest causal tiles go first, with fully masked key tiles skipped per warp.

- The hardware confirmed the occupancy change: **1 → 3 attention blocks per SM**.
- Attention went from **0.92 to 0.55 ms** (1.75 → 3.0 TFLOP/s), and the layer from 2.11 to 1.78 ms. Every op still
  matches the CPU reference to the same error as g2.
- That is less than the 1.3–1.5 ms I estimated beforehand. Attention is still the largest single op (31%), at 5% of
  the tensor-core roof: the softmax between the two matmuls runs on ordinary FP32 units with two lanes per row, and
  each warp syncs through shared memory twice per 32 keys.

**Where the remaining 2.2× gap to PyTorch is.** The four matmuls now take 1.17 ms at 9–14 TFLOP/s; cuBLAS ran the
same shapes at 26–28 TFLOP/s in the GEMM ladder (`results/T4_gemm.json`), so they could be about 0.6 ms. The WMMA
kernel loads tiles with plain loads and one buffer, so loads and math do not overlap. Next on this rung: double
buffering in the matmul, then a softmax done in the fragments.

**g4: what double buffering did.** `gemm_wmma_db` overlaps loading the next k-tile with the tensor-core work on the
current one (through registers: sm_75 has no `cp.async`), needs one barrier per k-step instead of two, and gives each
warp a 64 × 32 tile, so it does 8 MMAs per 6 fragment loads instead of 4 per 4. A first version kept the prefetched
tile in an `int4` array that the compiler moved to a 96-byte stack frame, which would have defeated the point; `__ldg`
loads fixed it before the run.

| Matmul (T = 1024) | g3 | g4 | |
|---|---|---|---|
| qkv (N = 2304) | 0.270 ms, 13.4 TFLOP/s | **0.215 ms, 16.9** | 288 blocks |
| fc1 (N = 3072) | 0.398 ms, 12.2 | **0.299 ms, 16.3** | 384 blocks |
| fc2 (N = 768, K = 3072) | 0.399 ms, 12.1 | 0.363 ms, 13.3 | 48 blocks for 40 SMs |
| attn_out (N = 768) | 0.143 ms, 8.5 | 0.145 ms, 8.3 | 48 blocks for 40 SMs |

The wide matmuls gained 25–33%. The two with N = 768 barely moved: with 128 × 64 tiles they have only 48 blocks, so
the second "wave" runs 8 blocks on 40 SMs. That is the next fix (split-K, or smaller tiles for narrow N). Attention,
the same kernel as g3, measured 0.612 ms here against 0.562 ms in g3's slot of the same run: about 9% run-to-run
variation on a power-capped T4, which is the noise floor for comparing single ops.

## Inference decode: one token at a time ([`decode.cu`](decode.cu), `make gpu-decode`)

Everything above is *prefill*: all 1024 tokens at once, big matmuls, limited by tensor-core FLOP/s. A chatbot spends
most of its time in *decode*: one new token per sequence per step, reusing the keys and values of earlier tokens from
a **KV cache** instead of recomputing them. Each step still reads all 14.2 MB of FP16 weights plus the sequence's
cache (3 KB per earlier token) to do about 2 FLOPs per weight byte, so the roof that matters is DRAM bandwidth
(232 GB/s measured), and the score is the percentage of that bandwidth a step achieves. Decoding B sequences together
reads each weight once for all of them: that is why serving systems batch.

| Version | Matrix × vectors | Attention |
|---|---|---|
| `d0_simple` | one thread per output column, whole K loop in the thread: 6 blocks for N = 768 on a 40-SM GPU | one block per (head, sequence) |
| `d1_split` | split-K: 64 columns × 64 rows per block, FP32 `atomicAdd` of partial sums, small epilogue for bias / GELU / residual | flash-decoding: a head's keys split across blocks, each with its own softmax max and sum, merged exactly by a combine kernel |
| `d2_fused` | d1 in one kernel per op: LayerNorm computed inside the next matrix-vector product while it loads x; the block that finishes last for its 64 columns (a counter after `__threadfence`) adds bias / GELU / residual and writes the new k, v into the cache | the last attention block of each (head, sequence) does the combine: 5 kernels per step instead of 13 |
| `d3_graph` | d2 captured once per batch size as a **CUDA graph** and replayed every step. The position lives in GPU memory, so the same graph serves every step, as in a real generation loop | |
| `d4_adaptive` | d3 at batch 1 and 4. At batch 16 and 32: every matrix-vector product on **tensor cores** (the batch is the M side of a 16 × 16 WMMA tile), and LayerNorm statistics made **once** per step (a small kernel for x; for h, the attention-output op adds each row's sum and sum of squares as it writes h) instead of in every block | same as d3 |

**Check.** From an empty cache, the 1024 golden tokens are decoded one at a time, and the output at every position
must match the golden output of the full-sequence layer, which checks the cache as well as the kernels. Every timed
configuration (batch 1, 4, 16, 32; context 128, 512, 1024) is checked against the golden row it produces.

### Results (Colab Tesla T4, `results/T4_decode_run1_log.txt`)

Both versions matched the golden output at **all 1024 positions** decoded from an empty cache (max error 8e-4, FP16),
and every timed configuration matched its golden row.

![decode](../results/T4_decode.png)

| Batch, context 1024 | d0_simple | d1_split | d1: % of DRAM roof |
|---|---|---|---|
| 1 | 269 µs | **123 µs** | 60% |
| 4 | 660 µs | **164 µs** | 70% |
| 16 | 2191 µs | **367 µs** | **76%** (176 GB/s) |
| 32 | 3367 µs | 770 µs | 64% |

- **Split-K and flash-decoding: 2.2× at batch 1, 6× at batch 16.** d0 gets *slower per byte* as the batch grows (each
  thread loops over every sequence with only 6–24 blocks in flight); d1 keeps all 40 SMs busy.
- **Batching is nearly free until the KV cache dominates.** At context 128, batch 16 costs 164 µs against 111 µs for
  batch 1: 11× more tokens per second (97,700 vs 9,000 for this layer). At context 1024 each sequence brings its own
  3 MB of cache, so the gain shrinks to 5.4×.
- **Batch 32 falls off** (28% of the roof at context 128). The 32-sequence split-K kernel uses 40 KB of shared memory
  and 161 registers per thread, so likely only one block fits per SM, and at 32 FLOPs per weight byte the FP32 CUDA
  cores start to matter too. Serving systems switch to tensor-core matmuls at this size; so should we.
- **Where batch 1 loses its last 40%.** The ideal step, 17.3 MB at 232 GB/s, is 75 µs; d1 takes 123. A step is 13
  kernel launches, and the tiny ones (LayerNorm of one row: 12 µs, KV append: 7 µs) are mostly launch and latency.
  Next: CUDA Graphs to remove launch overhead, LayerNorm fused into the next matrix-vector product (as Triton t2 does),
  and the epilogue folded into the split-K kernel.

### d2 and d3: fewer launches for batch 1 (`results/T4_decode_run2_log.txt`)

All four versions matched the golden output at all 1024 positions, and every timed configuration matched.

| Context 1024 | d1_split | d2_fused (5 kernels) | d3_graph (1 graph launch) |
|---|---|---|---|
| batch 1 | 120.8 µs (62%) | 114.6 µs (65%) | **108.8 µs (69%)** |
| batch 4 | 162.4 µs (71%) | 151.3 µs (76%) | **147.5 µs (78%)** |
| batch 16 | **348.9 µs (80%)** | 428.9 µs (65%) | 427.2 µs (65%) |
| batch 32 | **718.6 µs (69%)** | 1100.6 µs (45%) | 1103.7 µs (45%) |

- **Batch 1: 120.8 → 108.8 µs, 10% faster** (69% of the DRAM roof). Fusion saved 6 µs, the graph another 6 µs.
- **Less than hoped.** The tiny kernels cost about 25 µs timed alone, but only about 12 µs came back. Timed alone, a
  kernel's time is mostly launch latency, and the GPU already overlaps part of that between back-to-back launches. The
  remaining 34 µs to the 75 µs ideal is inside the big kernels: each split-K block reads only 8 KB of weights, which
  is too little work to hide DRAM latency, and every op ends with a tail where few blocks are still running.
- **Batch 16 and 32 got worse, as predicted.** Every block recomputes the LayerNorm statistics of all its rows: at
  batch 32 that is 432 blocks each reading 98 KB of activations, about 40 MB of extra L2 traffic per op. The fix is
  to compute the statistics once (in the previous op's last block) and pass them along. So the best version depends
  on the batch: d3 for 1 to 4 sequences, d1 for 16 and more, which is how serving systems pick kernels too.

### d4: one version best at every batch (`results/T4_decode_run3_log.txt`)

All five versions matched the golden output at all 1024 positions, and every timed configuration matched.

| Context 1024 | d1_split | d3_graph | **d4_adaptive** | d4: % of DRAM roof |
|---|---|---|---|---|
| batch 1 | 120.8 µs | 110.1 µs | **110.6 µs** | 67% |
| batch 4 | 161.8 µs | 148.8 µs | **149.1 µs** | 77% |
| batch 16 | 349.6 µs | 440.0 µs | **337.1 µs** | **82%** (191 GB/s) |
| batch 32 | 735.2 µs | 1114.0 µs | **624.4 µs** | 79% |

- **d4 is the best or tied at every batch and context**, so one version now covers all of them.
- **Batch 32, context 128: 372.7 → 248.3 µs (1.5× over d1, 3.4× over d3).** Tensor cores remove the FP32 FLOP limit
  and use 73 registers instead of 163, so more blocks fit on each SM. 129,000 tokens per second for this layer.
- **Batch 16, context 1024: 82% of the DRAM roof**, the best of any decode configuration.
- What is left at batch 32 and short contexts (46%): each step reads only 15 MB, so fixed costs (launch, the
  last-block tails, attention with one block per head and sequence) weigh more.

**A fourth impossible number.** Timed alone, the qkv matrix-vector product took 12.5 µs, which would be 283 GB/s, above
the 232 GB/s the T4's memory can deliver. Its 3.5 MB of weights fit in the T4's 4 MB L2 cache, so timing it alone in a
loop measures the cache, not DRAM. The whole-step numbers stream 17–115 MB per step, far more than L2, and are the ones
reported; the per-op times are kept in the JSON with that caveat.

## Real GPT-2 writing text ([`gpt2.cu`](gpt2.cu), `make gpu-gpt2`)

The decode kernels above, run as a whole model: GPT-2 small (124M parameters) with OpenAI's trained weights, from a
prompt to 200 new tokens of text.

- **Export** ([`gpt2_hf.py`](gpt2_hf.py)): Hugging Face's weights written in this repo's layout. GPT-2's `Conv1D` layers
  already store `x @ W`, and its qkv output is `[q | k | v]` split into heads of 64, the layout `decode.cu` uses.
- **One step, all on the GPU, one CUDA graph:** the embedding (`wte[token] + wpe[pos]`), 12 × the batch-1 block
  (d2: 5 kernels each), the final LayerNorm and the logits against the tied embedding (the same split-K kernel over
  50,304 columns), and an argmax that writes the next token and advances the position. Token and position live in GPU
  memory, so the CPU only replays the graph: no copy or synchronisation between tokens.
- **Checks:** the weight layout is tested without a GPU: [`gpt2_ref.py`](gpt2_ref.py), a NumPy copy of the CUDA
  computation, reproduces Hugging Face's logits and greedy tokens on a small random GPT-2 (`pytest -k gpt2`). On the
  GPU, the logits at the last prompt position are compared with Hugging Face in FP32, and the generated tokens with
  Hugging Face's greedy output (FP16 weights can make the two part ways after many tokens).
- **Score:** tokens per second at batch 1 against Hugging Face (FP32 and FP16, KV cache on), and the fraction of the
  memory roof: a token reads 247 MB of FP16 weights, so the T4's 232 GB/s allows at most about 940 tokens per second.

### Results (Colab Tesla T4, `results/T4_gpt2_run2_log.txt`)

| Batch 1, 200 new tokens | Tokens per second | ms per token | Same tokens as ours |
|---|---|---|---|
| Hugging Face, FP32, eager | 90.6 | 11.04 | all 200 |
| Hugging Face, FP16, eager | 95.3 | 10.49 | first 30 |
| Hugging Face, FP16, **static KV cache + `torch.compile`** (CUDA graphs) | 266.1 | 3.76 | all 200 |
| **Ours: CUDA, one graph of 63 kernels per token** | **654** | **1.53** | |

- **Correct:** the logits at the last prompt position match Hugging Face FP32 to 3e-4 (relative), with the same top 5;
  all 200 greedy tokens are identical to Hugging Face FP32, and to Hugging Face's compiled FP16.
- **2.5× faster than Hugging Face's fastest batch-1 setup**: its static KV cache, which makes `generate()` compile
  the model with `torch.compile(mode="reduce-overhead")` and replay each step as a CUDA graph, as ours does
  (`compiled_by_generate: True` in the log). The eager loops (about 10 ms per token in FP32 and FP16 alike) are
  limited by Python and launch overhead, not by the GPU; against them ours is 6.9×, but 2.5× is the fair number.
- **Why ours is still faster:** both run as CUDA graphs, so the difference is the kernels. Ours read the weights at
  162 GB/s (70% of the measured DRAM roof); Hugging Face compiled reaches 66 GB/s (28%). At batch 1 its matrix
  products are cuBLAS GEMMs with one row, and LayerNorm, the bias and GELU are separate passes; ours are split-K
  matrix-vector products with LayerNorm and the epilogue folded in.
- **More accurate than Hugging Face's eager FP16**, which parts ways at token 30. Ours stores weights in FP16 but
  keeps activations, LayerNorm, softmax and every sum in FP32.
- **What is left:** 1.53 ms against 1.07 ms at the memory roof. Each layer runs at about decode.cu's batch-1
  fraction (67%), and the LM head adds 77 MB per token.
- Earlier run, timed differently (`results/T4_gpt2_run1_log.txt`): 648 against 94 tokens/s, the same tokens.
- **The text repeats itself** ("they were very intelligent, and ..."). That is GPT-2 small under greedy decoding;
  Hugging Face FP32 writes exactly the same text. Sampling (temperature, top-k) would fix it.

### INT8 weights (`bin/gpt2 ... int8`, `results/T4_gpt2_run3_log.txt`)

Every weight matrix, the LM head included, stored as INT8 with one FP32 scale per output column (absmax / 127,
quantized on the GPU at load). `gemv_q8` reads 4 INT8 columns per lane with one 32-bit load and applies the scale
once to the finished sum; activations, LayerNorm, softmax and all sums stay FP32.

| Same run, batch 1 | Tokens per second | MB read per token | Teacher-forced top-1 = HF FP32 | Perplexity of HF FP32's text |
|---|---|---|---|---|
| Hugging Face FP16, compiled + CUDA graphs | 323.4 | | | |
| Ours, FP16 weights | 656.7 | 247 | 100.0% | 1.619 |
| **Ours, INT8 weights** | **1,045** | 124 | 95.5% | 1.645 (+1.6%) |

- **1.59× faster than our FP16, 3.2× Hugging Face compiled in the same run.** Half the bytes did not give half
  the time, and the two runs show why. Fitting time = fixed + bytes / bandwidth to them gives about **0.39 ms fixed
  per token and 217 GB/s for the weight bytes** (94% of the roof). (Two points and two different matrix kernels, so
  this is an estimate.) The weights already stream at nearly full speed; what INT8 exposed is the per-token fixed
  cost of 63 small kernels: launch gaps, last-block tails, attention, LayerNorm statistics. That is the next target.
- **Quality: a small, measured loss.** With Hugging Face FP32's 200 tokens given one at a time (teacher forcing), INT8
  picks the same next token 95.5% of the time and the perplexity of that text rises 1.6% (1.619 → 1.645). FP16 picks
  the same token every time.
- **Free-running text parts ways at token 8**, as expected once one argmax flips: after that the two models continue
  different texts. The INT8 text is fluent (and, by chance, repeats itself less). Teacher forcing is the fair measure;
  the first-divergence count is not.
- **Logits** at the last prompt position: 1.3% max relative error against FP32 (FP16: 0.05%), same top 5.
