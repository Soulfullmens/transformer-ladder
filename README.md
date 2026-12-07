# transformer-ladder

**One transformer layer, optimized at every level of the stack, from a single CPU core to multiple GPUs, with
rooflines that show how close each version gets to the hardware's limit.**

Most portfolios show a model that was trained. This repo shows the layer underneath, made fast by hand: C with
AVX-512, CUDA with tensor cores, Triton, and a hand-written all-reduce across GPUs. Every step is measured, checked
against a reference, and explained. It follows a six-layer learning path (the "ladder" below): computer architecture →
performance engineering → multi-GPU → AI compilers → chip design → staying current.

**The workload:** one GPT-2-small decoder layer (T = 1024, d = 768, 12 heads, MLP 3072): 16.2 GFLOP and 110 MB of
compulsory DRAM traffic per forward pass. It's defined once in [`spec/layer.py`](spec/layer.py), which writes a golden
input/weights/output file that every implementation (C, CUDA, Triton, multi-GPU) is checked against.

## Results so far

**CPU, 4 cores ([Layer 2 log](L2_perf/LOG.md)): 48.6 s → 10.4 ms, 4,691× faster.** In FP32 on the AVX-512 vector
units it reaches 50% of the measured roof (39.9 ms, 1,218×). Then the matmuls *and* FlashAttention move onto the CPU's
built-in matrix engine (Intel AMX, BF16), the CPU's version of a GPU tensor core, for another 3.9×. On the roofline,
that faster engine moves the ridge point from 19 to 307 FLOP/byte and turns attention memory-bound, the same shift
that drove FlashAttention-4 on GPUs.

![speedup](results/speedup_cpu.png)
![CPU roofline](results/roofline_cpu.png)

**All-reduce, 4 MPI ranks ([Layer 3](L3_allreduce/README.md)):** a hand-written ring is correct at every size,
matches the library `MPI_Allreduce`, and is 2.5–3.5× faster than a naive reduce-to-root on large messages.

**Training on several processes ([Layer 3b](L3b_data_parallel/README.md)):** the layer's backward pass in NumPy
(checked by finite differences) and in C (within 1e-6 of NumPy), then data-parallel training with *our* ring: 1, 2 or
4 processes give the same loss curve (to 5e-9). Overlapping communication with the backward pass hides it, but on a
4-core CPU the communication thread steals compute. ZeRO-1 (each process updates only 1/P of the weights) wins:
**88% weak-scaling efficiency at 4 ranks** vs 80% for plain all-reduce.

![training](results/L3b_training.png)

**GPU (T4, first run, [log](results/T4_run1_log.txt)):** every kernel is correct on real hardware. The GEMM ladder
on the fc1 shape goes naive 0.42 → shared-memory tiles 0.84 → register tiles 3.6 TFLOP/s (59% of cuBLAS FP32), and
hand-written tensor cores (WMMA, FP16) reach 15.5 TFLOP/s against cuBLAS's 26.1. The ring all-reduce is exact at every
size (24 GB/s bus bandwidth on one GPU). That run also caught a bug in the peak benchmark (an impossible 109 TFLOP/s
tensor-core "peak"), now fixed. Re-run, and 2-GPU NCCL comparison, pending.

## The ladder

| # | Layer | What to learn | What gets built here | Status |
|---|---|---|---|---|
| 1 | [Computer architecture](L1_roofline/README.md) | pipelines, caches, memory hierarchy, roofline | measured CPU/GPU roofs; roofline tool; CUDA GEMM ladder on the layer's shapes | CPU done · GPU written, not run |
| 2 | [Performance engineering](L2_perf/LOG.md) | profiling, vectorization, cache-aware code | the layer in C, 9 versions (FP32 vector → AMX matrix engine), every step measured and explained | **done: 4,691×** |
| 3 | [Multi-GPU and interconnect](L3_allreduce/README.md) | all-reduce, NCCL, MPI, RDMA, NVLink | ring all-reduce over MPI and over CUDA, vs MPI and NCCL; [data-parallel training](L3b_data_parallel/README.md) with overlap and ZeRO-1 | MPI + CPU training done · GPU written, not run |
| 4 | [Compilers for AI](L4_compilers/README.md) | how PyTorch becomes kernels | fused Triton kernels for the layer; one compiler pass | planned |
| 5 | [Chip design](L5_chip/README.md) | Verilog, systolic arrays | a tiny int8 systolic matmul array → Tiny Tapeout | gated on 1–3 |
| 6 | [Stay current](L6_reading/README.md) | where the industry is going | a weekly deep-dive log | log started |

Order: **1 → 2 → 3 is the core path.** 4 makes you valuable to AI companies, and 5 makes you rare. Don't start 5
until 1–3 are done.

## The proof project: what "done" means

A single repo where this one layer is optimized at every level, with rooflines that show how close each version
gets to the hardware's limit:

- [x] **CPU:** the layer in C from 0.33 → 1,562 GFLOP/s, every step logged, per-op roofline against both the vector
      and the matrix-engine roof
- [ ] **One GPU:** the layer in CUDA on a T4: tensor-core GEMMs with fused epilogues + causal flash attention, each
      op on the roofline, and the whole layer compared against PyTorch eager and `torch.compile`
- [ ] **Triton:** the same fused kernels in Triton, vs your CUDA and vs Inductor's output
- [x] **Multiple processes (CPU):** backward pass, data-parallel training with our ring all-reduce, bucketed
      overlap and ZeRO-1, scaling efficiency and a time breakdown
- [ ] **Multiple GPUs:** your ring all-reduce vs NCCL on 2 GPUs (written, needs a GPU run)
- [ ] **One-page summary:** a table of version → time → % of roof at every level, and the three biggest lessons

## Layout

```
  spec/layer.py           the layer: reference forward, FLOP/byte inventory per op, golden file writer
  L1_roofline/            cpu_peak.c, roofline.py, cuda/{peak,gemm}.cu
  L2_perf/                v0_naive.c … v8_amx_attention.c, bench.c, median.py, LOG.md
  L3_allreduce/           ring.h (the ring), ring_mpi.c, ring_cuda.cu, plot.py
  L3b_data_parallel/      layer_train.h (forward+backward in C), gradcheck.c, dp_train.c, run.py, plot.py
  L4_compilers/ L5_chip/ L6_reading/   plans
  tools/cuda_check.sh     compile-check CUDA for sm_75 without a GPU (clang + ptxas)
  results/                measured JSON + plots (committed; each file says which machine)
  data/                   golden files (generated, not committed)
```

## Running it

On a CPU (Linux, gcc with OpenMP; AVX-512 or AVX2 for the fast versions; OpenMPI for `mpi`):

```bash
pip install numpy matplotlib
```

```bash
make golden cpu-peak l2 roofline
```

```bash
make mpi
```

```bash
make gradcheck dp
```

Running as root (e.g. in a container)? OpenMPI needs `make mpi dp MPIFLAGS=--allow-run-as-root`.

`v3` and later use AVX-512 intrinsics, and `v7`/`v8` need Intel AMX (Sapphire Rapids or newer Xeons). On other
machines, build only the versions your CPU supports, e.g. `make -C L2_perf run V="v0_naive v1_loop_order v2_blocked"`.
Porting the v3 microkernel to AVX2 (6 × 16 tile, 12 ymm accumulators) is a good exercise.

### Running on Kaggle (GPU)

1. New notebook → Settings → Accelerator → **GPU T4 × 2** (two T4s, which Layer 3 needs; one T4 works for Layer 1).
2. In a cell:
   ```bash
   !git clone https://github.com/Soulfullmens/transformer-ladder && cd transformer-ladder && make gpu
   ```
   If NCCL isn't installed system-wide, `tools/nccl_flags.sh` finds the copy that PyTorch's pip package brings.
3. Copy `results/T4_*.json`, `L3_cuda.json` and the `.png` files back into the repo and commit them. Write down the
   driver and CUDA versions the run printed: GPU numbers mean nothing without them.

If a kernel prints `WRONG`, it disagreed with cuBLAS or with the exact all-reduce check. That's the first thing to fix.

## Honesty rules for every number in this repo

- Every result is **measured**, checked against the golden output, and committed
  with the code that produced it. Nothing is estimated or copied from a spec sheet, except the T4 spec roof in
  `hw/t4_spec.json`, which is labelled as such. The machine is recorded next to the numbers: the CPU results so far
  come from the 4-core AVX-512 VM described at the top of the [Layer 2 log](L2_perf/LOG.md); GPU JSONs record the
  device name and the run prints driver and clocks.
- Rooflines use **measured** roofs (`cpu_peak.c`, `peak.cu`), not marketing peaks.
- Shared cloud machines are noisy (this VM: 5–35% between processes, and even the measured peaks move between
  days). Each version is run as 3 separate processes and the median is kept; all tables come from one session. Don't
  claim gains smaller than the noise.

## Related project

[Alien Silicon](https://github.com/Soulfullmens/alien-silicon) simulates chips nobody has built and asks AI to write
kernels for them. This repo is the opposite: real hardware, measured. They meet in two places. The T4 roofs measured
here can calibrate Alien Silicon's `t4.json` chip profile, and the hand-written CUDA kernels here are the baselines
that its engine-found kernels must beat.

## License

AGPL-3.0, the same as Alien Silicon. Change it before the first outside contribution if you'd prefer MIT/Apache.
