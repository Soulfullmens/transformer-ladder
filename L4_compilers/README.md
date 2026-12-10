# Layer 4: compilers for AI

**Learn:** how PyTorch code becomes kernels (TorchDynamo → FX graph → Inductor → Triton → PTX).
**Build:** a small op or optimization pass in Triton or MLIR.

**Start after Layers 1–3.** This layer is what makes you valuable to AI companies. It doesn't block the core path.

## Plan for this repo

The layer gets a fourth implementation, after C (Layer 2) and CUDA (Layer 1):

1. **See what the compiler does today.** `torch.compile` the reference layer (`spec/layer.py`, ported to
   PyTorch) with `TORCH_LOGS=output_code` and read the Triton kernels Inductor writes. Which ops did it fuse? Did it
   fuse bias + GELU into the fc1 matmul the way Layer 2 v5 does by hand? Put its kernels on the T4 roofline.
2. **Write the fused kernels yourself in Triton:**
   - `layernorm_matmul`: LayerNorm fused into the A-load of the following matmul (Layer 2 "what is left" item 3).
   - `flash_attention_causal`: start from the Triton tutorial, then make it skip fully-masked blocks.
   - `matmul_bias_gelu` / `matmul_bias_residual`: the Layer 2 v5 epilogues.
   Check each against the golden file. Triton's interpreter (`TRITON_INTERPRET=1`) runs kernels on CPU for
   correctness when no GPU is around.
3. **One compiler pass.** Pick one:
   - *MLIR:* do the Toy tutorial (chapters 1–7), then add a pass that fuses `transpose(transpose(x))` and an
     elementwise-into-matmul fusion to your Toy dialect.
   - *Inductor:* write a custom FX graph pass (`torch._inductor.config.post_grad_custom_post_pass`) that rewrites
     `gelu(x @ w + b)` into your fused Triton kernel, and show the speedup on the full layer.

**Done when:** a results JSON + roofline for the Triton layer on the T4, next to the CUDA and cuBLAS numbers, and a
short write-up of one thing the compiler did better than you and one thing you did better than it.

## What is built so far

- [`layer_triton.py`](layer_triton.py): the whole layer in Triton, FP16 with FP32 accumulation like CUDA g2/g3.
  - **t1_triton:** a LayerNorm kernel; one autotuned matmul kernel with bias / GELU / residual fused into its
    epilogue; causal FlashAttention with the heaviest query blocks first.
  - **t2_ln_fused:** the LayerNorms stop being kernels. A tiny kernel computes each row's mean and 1/std, and the
    next matmul normalises its A tiles while loading them, so the normalised activations are never written.
  - It also times our Triton matmul against `torch.matmul` (cuBLAS) on every shape of the layer.
- [`inductor_dump.py`](inductor_dump.py): compiles the PyTorch layer and saves the code Inductor generates, listing
  each generated kernel (its name says which ops it fused) and the calls it leaves to cuBLAS and the attention library.
- **Checked without a GPU:** Triton's CPU interpreter runs both versions and matches the float64 reference at every
  op, with the same errors as CUDA g2/g3 (`tests/test_layer.py::test_triton_layer_in_interpreter`). On a CPU,
  Inductor already shows its choice: matmuls go to `addmm` (a library), LayerNorm + residual add and GELU become
  generated kernels, so GELU is *not* fused into the matmul there.

## First T4 run: correct, and slow for a reason worth knowing

Both Triton versions are **correct** on the T4 at every op (T = 128) and at the output (T = 1024). They are also
**slow**: 30.0 ms (t1) and 31.2 ms (t2), against 1.78 ms for our CUDA g3 and 0.80 ms for PyTorch
(`results/T4_triton_run1_log.txt`).

| Matmul (T = 1024, FP16) | Triton | cuBLAS |
|---|---|---|
| qkv | 1.3 TFLOP/s | 31.7 TFLOP/s |
| attn_out | 1.3 | 16.4 |
| fc1 | 1.3 | 24.1 |
| fc2 | 1.3 | 24.3 |

**Why.** [`codegen_check.py`](codegen_check.py) compiles the same kernels ahead of time, with no GPU needed, and
counts instructions (`results/triton_codegen_check.txt`):

| Target | matmul: tensor-core mma / FMA | attention: mma / FMA, spills |
|---|---|---|
| sm_75 (T4) | **0** / 1024 | **0** / 4104, 9.8 KB spilled per thread |
| sm_80 (A100 class) | 16 / 0 | 64 / 2, no spills |

Triton 3.x has no tensor-core path for Turing: on sm_75 `tl.dot` becomes plain FMAs. Attention is worse, because the
FMA version of a 64 × 64 tile needs more registers than exist, so ptxas spills to local memory (18.9 ms, slower than
our FP32 CUDA FlashAttention at 1.0 ms). The autotuner picked the smallest tile every time, which fits.

**What torch.compile does on the same T4** (`results/T4_inductor.json`). It generates only 4 Triton kernels, all
memory-bound: LayerNorm 1; residual add + LayerNorm 2; bias + GELU; bias + residual. The matmuls go to cuBLAS
(`addmm`, `mm`) and attention to PyTorch's memory-efficient kernel. So Inductor knows Triton's matmul would lose on
this GPU and does not use it. (`max_autotune_gemm`, which would try Triton matmuls, is off: "not enough SMs".)

**One thing the compiler did better than us, one thing we did better** (the "done when" of this layer):
- *Compiler:* choosing not to generate the matmuls. Its cuBLAS calls run at 16–32 TFLOP/s; our WMMA kernel at 9–14.
- *Us:* fusion. Inductor runs bias + GELU as a separate pass over the 1024 × 3072 fc1 output after cuBLAS has written
  it, because cuBLAS cannot take a custom epilogue. Our CUDA g2/g3 fuse bias, GELU and residual into the matmul.

**Next for this layer:** the Triton numbers only mean something on sm_80 or newer (no free Colab or Kaggle GPU has
it). The fair next steps on the T4 are the Inductor pass (step 3 above: fuse GELU into a matmul that has a tensor-core
path, i.e. our CUDA kernel), or running `make gpu-triton` on any Ampere GPU if one becomes available.

## Resources

- Triton source and tutorials (`python/tutorials/`: 03 matmul, 06 fused attention).
- MLIR Toy tutorial (mlir.llvm.org/docs/Tutorials/Toy/).
- PyTorch 2 paper (Ansel et al., ASPLOS 2024): Dynamo + Inductor design.
