# transformer-ladder

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Soulfullmens/transformer-ladder/blob/main/notebooks/gpt2_on_t4.ipynb)
&nbsp;Run the GPT-2 comparison yourself on a free GPU in about 5 minutes, or try your own prompt.

**A GPT-2 inference engine and a transformer layer, written by hand in CUDA and C and measured against the roofline
at every step. On a free Tesla T4 it runs GPT-2 small 2× faster than Hugging Face with `torch.compile`, producing
the same tokens.**

![GPT-2 small on a Tesla T4: this repo's CUDA engine against Hugging Face](results/T4_gpt2.png)

**In 30 seconds**

- **GPT-2 small (124M, OpenAI's weights) at 657 tokens/s in FP16 and 1,045 in INT8**, batch 1 on a T4. Hugging Face
  with a static KV cache and `torch.compile` (CUDA graphs) reaches 323 in the same session. The FP16 engine writes
  the same 200 tokens as Hugging Face FP32; INT8 costs 1.6% perplexity.
  [How](L2_gpu/README.md#real-gpt-2-writing-text-gpt2cu-make-gpu-gpt2)
- **Every token is one CUDA graph of 63 kernels**: split-K matrix-vector products with LayerNorm, bias, GELU and the
  KV-cache write fused in, flash-decoding attention, argmax on the GPU. The CPU does not touch a token in between.
- **One layer, five levels down the stack**: C on a CPU (48.6 s → 10.4 ms with AVX-512 and Intel AMX), CUDA tensor
  cores (33.4 → 1.70 ms), Triton, and a hand-written ring all-reduce for data-parallel training (ZeRO-1, 88%
  efficiency).
- **Measured, not claimed**: every number is checked against a reference, placed on a measured roofline, and kept
  with its run log, including [four numbers that turned out to be wrong](#four-numbers-that-were-wrong-and-what-they-taught).

The layer is GPT-2-small's decoder block (d = 768, 12 heads, MLP 3072). It is defined once in
[`spec/layer.py`](spec/layer.py), which writes a golden input/weights/output file that every implementation is
checked against, op by op. A plain-language account of the project is in [WRITEUP.md](WRITEUP.md).

## Results at a glance

| Level | Hardware | Start | Best | Speed-up | Reference point |
|---|---|---|---|---|---|
| [CPU](L2_perf/LOG.md) | 4 cores, AVX-512 + AMX | 48.6 s | **10.4 ms** | 4,691× | FP32 version at 50% of the measured roof |
| [One GPU](L2_gpu/README.md) | Tesla T4 (Colab) | 33.4 ms | **1.70 ms** | 19.7× | PyTorch FP16: 0.80 ms (`torch.compile`) |
| [Inference decode](L2_gpu/README.md#inference-decode-one-token-at-a-time-decodecu-make-gpu-decode) | Tesla T4, KV cache | 266 µs/token | **110 µs/token** | 2.4× (6.5× at batch 16, 5.4× at batch 32) | **82% of the DRAM roof** at batch 16 |
| [Real GPT-2 writing text](L2_gpu/README.md#real-gpt-2-writing-text-gpt2cu-make-gpu-gpt2) | Tesla T4, 124M parameters | Hugging Face, compiled + CUDA graphs: 266–323 tokens/s | **657 FP16, 1,045 INT8** tokens/s | 2.0–2.5× FP16, 3.2× INT8 | FP16: all 200 tokens = Hugging Face FP32; INT8: perplexity +1.6% |
| [All-reduce](L3_allreduce/README.md) | 4 MPI processes | naive reduce-to-root | ring | 2.5–3.5× | matches `MPI_Allreduce` |
| [Data-parallel training](L3b_data_parallel/README.md) | 4 MPI processes | plain all-reduce, 80% | ZeRO-1, **88%** | | weak-scaling efficiency |
| [Triton](L4_compilers/README.md) | Tesla T4 | | 30 ms, correct | | explains why: no tensor-core path on sm_75 |

![The whole layer on a Tesla T4](results/T4_layer.png)

## What this shows

- **Kernel engineering on CPU and GPU.** Cache blocking, an AVX-512 microkernel, Intel AMX tiles, shared-memory and
  register tiling, WMMA tensor cores, fused epilogues (bias, GELU, residual inside the matmul), and FlashAttention
  written three times (C, CUDA FP32, CUDA tensor cores).
- **LLM inference.** Token-by-token decode with a KV cache, split-K matrix-vector products and flash-decoding,
  scored against memory bandwidth, the real limit of serving.
- **A real model, end to end.** GPT-2 small with OpenAI's weights generating text: one CUDA graph per token,
  the same 200 tokens as Hugging Face FP32, 2–2.5× faster than Hugging Face compiled with CUDA graphs;
  INT8 weights reach 1,045 tokens/s for a 1.6% perplexity cost.
- **Performance analysis, not just speed.** Measured roofs instead of spec-sheet peaks, a per-op roofline for every
  version, and a profile that says where the remaining time goes and why.
- **Distributed training from first principles.** A backward pass checked by finite differences, a ring all-reduce,
  communication overlap, and ZeRO-1 sharding of the optimizer.
- **Compilers.** What `torch.compile` actually generates for this layer, and an instruction-level check of what Triton
  emits for different GPU generations.

## Four numbers that were wrong, and what they taught

Benchmarks lie quietly. Each of these was caught because the number was physically impossible, and each run is kept
in `results/` as a log.

1. **A tensor-core "peak" of 109 TFLOP/s on a GPU whose spec is 65.** The benchmark read only part of its result, so
   the compiler most likely deleted half the work. Reading every element gave 62.0 TFLOP/s.
2. **A clock speed of 209 MHz.** The in-kernel clock reading moved around the maths. Sampling `nvidia-smi` instead
   showed the real story: the T4 sat at its 70 W power cap and ran at 1380 MHz, not its 1590 MHz boost. The measured
   FP32 roof matches that clock to 0.3% (40 SMs × 64 lanes × 2 × 1.38 GHz = 7.07 TFLOP/s; measured 7.05).
3. **Triton at 1.3 TFLOP/s against cuBLAS at 24–32.** The kernels were correct. Compiling them for the T4 (sm_75) and
   for an A100-class GPU (sm_80) and counting instructions showed why: on sm_75, Triton emits **0** tensor-core
   instructions and falls back to plain FMAs. `torch.compile` on the same GPU avoids this by sending matmuls to cuBLAS.
4. **A matrix-vector product at 283 GB/s on a GPU whose memory delivers 232.** Timed alone in a loop, its 3.5 MB of
   weights stayed in the T4's 4 MB L2 cache. Only whole decode steps, which stream far more than L2 holds, are reported.

## Where the GPU time goes

Version by version on the T4 (whole layer, T = 1024, all from one Colab session):

| Version | Time | What changed |
|---|---|---|
| g0, simple FP32 | 33.4 ms | attention writes and re-reads 48 MB of scores |
| g1, fused FP32 | 6.27 ms | FlashAttention: attention 17.3 → 1.06 ms; bias/GELU/residual fused into the matmuls |
| g2, FP16 tensor cores | 2.22 ms | every matmul and attention on tensor cores |
| g3, attention reworked | 1.83 ms | 3 attention blocks per SM instead of 1, output kept in tensor-core registers, heaviest tiles first: attention 0.98 → 0.56 ms |
| g4, matmul reworked | **1.70 ms** | double-buffered loads, larger warp tiles: wide matmuls 25–33% faster (qkv 16.9 TFLOP/s) |

The remaining 2.1× gap to PyTorch: our matmuls run at 8–17 TFLOP/s, cuBLAS at 24–32 on the same shapes, and the two
narrow ones (N = 768) leave most SMs idle in their last wave.
In the other direction, our kernels fuse GELU into the matmul, which `torch.compile` cannot do around a cuBLAS call.

![Every op on the T4 roofline](results/T4_layer_roofline.png)

## CPU and multi-process results

**CPU, 4 cores: 48.6 s → 10.4 ms.** The first 1,218× comes from loop order, blocking, an AVX-512 microkernel,
FlashAttention, fusion and OpenMP (39.9 ms, 50% of the measured FP32 roof). The last 3.9× moves the matmuls and
attention onto Intel AMX, the CPU's matrix engine. On the roofline that moves the ridge point from 19 to 307 FLOP/byte
and turns attention memory-bound. Every step is in the [Layer 2 log](L2_perf/LOG.md).

![CPU speed-up](results/speedup_cpu.png)

**Data-parallel training.** The layer's backward pass in C (within 1e-6 of NumPy, which is itself checked by finite
differences), trained on 1, 2 and 4 processes with our own ring all-reduce: the loss curves agree to 5e-9. Overlapping
communication with the backward pass hides it but, on a 4-core machine, the communication thread steals compute.
The biggest cost turned out to be the optimizer step, not communication, so ZeRO-1 (each process updates only its
quarter of the weights) wins: 88% weak-scaling efficiency at 4 processes.

![Training](results/L3b_training.png)

## Run it

**GPU, free, in Google Colab** (Runtime → Change runtime type → T4 GPU), one cell each:

```bash
!git clone https://github.com/Soulfullmens/transformer-ladder && cd transformer-ladder && make gpu-layer
```

```bash
!cd transformer-ladder && make gpu && make gpu-triton
```

```bash
!cd transformer-ladder && make gpu-gpt2 && make gpu-decode
```

`gpu-gpt2` downloads GPT-2 small, runs it with this repo's engine (FP16 and INT8) and with Hugging Face, and prints
both texts, the token agreement and the speeds. `gpu-layer` builds and checks every CUDA version of the layer, then times it against PyTorch. Any op that disagrees
with the CPU reference prints `WRONG` next to its name.

**CPU** (Linux, gcc with OpenMP; AVX-512 for v3 and later, Intel AMX for v7/v8; OpenMPI for the multi-process parts):

```bash
pip install numpy matplotlib pytest
```

```bash
make golden cpu-peak l2 roofline
```

```bash
make mpi gradcheck dp
```

As root in a container, OpenMPI needs `MPIFLAGS=--allow-run-as-root`. On a CPU without AVX-512, build only the early
versions: `make -C L2_perf run V="v0_naive v1_loop_order v2_blocked"`.

**Tests:** `pytest -q` checks the reference layer, the C versions, the backward pass, the GPU's CPU reference and (if
`torch` and `triton` are installed) the Triton kernels in Triton's CPU interpreter. They run on every push.

## Layout

```
spec/layer.py           the layer: reference forward and backward, FLOP/byte per op, golden files
L1_roofline/            measured CPU and GPU peaks, the GEMM ladder (naive → cuBLAS), roofline plots
L2_perf/                the layer in C, v0_naive … v8_amx_attention, and the log of every step
L2_gpu/                 the layer in CUDA, g0 … g4, checked op by op, vs PyTorch; decode.cu: KV-cache decode;
                        gpt2.cu: the whole GPT-2 model generating text, FP16 and INT8, vs Hugging Face
L3_allreduce/           ring all-reduce in MPI and CUDA
L3b_data_parallel/      forward + backward in C, data-parallel training, overlap, ZeRO-1
L4_compilers/           the layer in Triton, what torch.compile generates, Triton codegen check
notebooks/              one-click Colab notebook: GPT-2 against Hugging Face, and your own prompt
tools/cuda_check.sh     compile-check CUDA for the T4 on a machine without a GPU
results/                every measured number (JSON), plot and GPU run log, with the machine it came from
```

## How the numbers are kept honest

- Every result is measured, checked against the golden output, and committed with the code that produced it. Roofs
  are measured on the machine, not taken from spec sheets.
- Every result file names its machine. The CPU numbers come from a shared 4-core cloud VM. The GPU numbers come from
  free Colab T4s, and the GPU run logs are committed as pasted.
- Cloud machines are noisy: CPU versions run as 3 separate processes and keep the median, and gains smaller than the
  noise are not claimed. When PyTorch's own timings moved 2× between two Colab sessions, both were kept and the
  faster one is the baseline.

## Not done yet

- **Per-token fixed cost.** Comparing the FP16 and INT8 GPT-2 runs, the weights stream at about 94% of the memory
  roof, but each token also pays about 0.39 ms of fixed cost (63 small kernels, their tails and gaps). Fewer, larger
  kernels per layer are the next step.
- **Decode at batch 32** with short contexts reaches only 46% of the roof (d4); fixed per-step costs dominate there.
- **Multiple GPUs:** the CUDA ring all-reduce against NCCL is written but needs two GPUs; free Colab gives one.
- **Triton numbers that mean something** need an sm_80+ GPU (A100 class).

## How this was built

Written with Claude Code as an AI pair programmer. The design decisions, the GPU runs on Colab and the debugging of
each wrong number are documented step by step in the logs and commit history.

## License

AGPL-3.0.
