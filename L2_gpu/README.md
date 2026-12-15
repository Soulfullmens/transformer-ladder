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

Ours are from run 2 (`results/T4_layer_run2_log.txt`), all four versions in one session; run 1 agreed within 2%.
PyTorch is the faster of two sessions, because `torch.compile` varied up to 2× between them (FP16: 0.80 ms, then
1.64 ms).

| Version | Time | vs g0 | Notes |
|---|---|---|---|
| g0_fp32_simple | 31.5 ms | 1× | attention alone is 16.3 ms: writing and re-reading 48 MB of scores |
| g1_fp32_fused | 5.91 ms | 5.3× | FlashAttention: attention 16.3 → 1.0 ms. Within 1.3× of PyTorch FP32 (4.48–4.73 ms) |
| g2_fp16_tc | 2.11 ms | 15× | matmuls at 9–14 TFLOP/s on tensor cores; attention 0.92 ms (44%) |
| **g3_fp16_flash2** | **1.78 ms** | **17.7×** | attention 0.92 → **0.55 ms** (1.7×). 2.2× slower than `torch.compile` FP16 at its best, 1.8× slower than eager FP16 in the same session |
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

**g4: the matmul, waiting for its GPU run.** `gemm_wmma_db` overlaps loading the next k-tile with the tensor-core work
on the current one (through registers: sm_75 has no `cp.async`), needs one barrier per k-step instead of two, and gives
each warp a 64 × 32 tile, so it does 8 MMAs per 6 fragment loads instead of 4 per 4. Compile check: 183 registers, no
spills, no stack, 29.7 KB shared memory, so 2 blocks per SM. A first version kept the prefetched tile in an `int4`
array that the compiler moved to a 96-byte stack frame, which would have defeated the point; `__ldg` loads fixed it.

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

**Check.** From an empty cache, the 1024 golden tokens are decoded one at a time, and the output at every position
must match the golden output of the full-sequence layer, which checks the cache as well as the kernels. Every timed
configuration (batch 1, 4, 16, 32; context 128, 512, 1024) is checked against the golden row it produces.

**Status:** compile-checked for sm_75 (no spills, no stack), waiting for its first GPU run.
