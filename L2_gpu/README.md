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

Results: pending the first GPU run.
