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
- **Waiting for the T4 run:** `make gpu-triton`.

## Resources

- Triton source and tutorials (`python/tutorials/`: 03 matmul, 06 fused attention).
- MLIR Toy tutorial (mlir.llvm.org/docs/Tutorials/Toy/).
- PyTorch 2 paper (Ansel et al., ASPLOS 2024): Dynamo + Inductor design.
