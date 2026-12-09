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
| `torch_*` | cuBLAS | `scaled_dot_product_attention` (memory-efficient kernel on sm_75) | eager, and `torch.compile` |

**How it is checked.** `make gpu-layer` first runs every version on a small input (T = 128) and compares *each op's
output* against a CPU reference (`ref.h`, itself tested against NumPy in `tests/`). A wrong kernel is named
directly. Then the full T = 1024 run checks the final output against the golden file with the same limits as the CPU
versions (max abs error < 1e-3 for FP32, < 5e-2 for FP16) and times every op with CUDA events (median of 30).

## Results (Colab Tesla T4, T = 1024, first run; every op correct at T = 128 and the output correct at T = 1024)

![layer](../results/T4_layer.png)

| Version | Time | vs g0 | Notes |
|---|---|---|---|
| g0_fp32_simple | 31.9 ms | 1× | attention alone is 16.6 ms: writing and re-reading 48 MB of scores |
| g1_fp32_fused | 6.03 ms | 5.3× | FlashAttention: attention 16.6 → 1.0 ms. 16% slower than PyTorch FP32 eager (5.21 ms) |
| g2_fp16_tc | 2.14 ms | 14.9× | matmuls at 9–14 TFLOP/s on tensor cores. 2.7× slower than `torch.compile` FP16 (0.80 ms) |
| torch eager / compile FP32 | 5.21 / 4.48 ms | | cuBLAS SGEMM |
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
