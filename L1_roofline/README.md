# Layer 1: computer architecture and the roofline

**Learn:** pipelines, caches, the memory hierarchy, the roofline model.
**Build:** a roofline analysis of your own CUDA kernel.

## The one idea

A kernel is limited by compute or by memory traffic, whichever runs out first:

```
attainable FLOP/s = min( peak FLOP/s,  arithmetic intensity × bandwidth )
arithmetic intensity = FLOPs / bytes moved from DRAM
```

The **ridge point** (peak ÷ bandwidth) separates the two regimes. Measured here, the 4-core CPU has 809 GFLOP/s of
FP32 vector FMA and 42 GB/s of DRAM bandwidth, so its ridge is **19 FLOP/B**. Its AMX matrix engine does 12.8 TFLOP/s
in BF16, which moves the ridge to **307 FLOP/B**. A T4 on spec has 65 TFLOP/s (FP16 tensor) and 320 GB/s, a ridge of
**203 FLOP/B**. The same matmul (≈190 FLOP/B in FP32, ≈370 in BF16) is comfortably compute-bound on the CPU's vector
units, and *right at the ridge* on either matrix engine. The roofline tells you what to optimize before you profile
anything.

## What is here

| file | runs on | what it does |
|---|---|---|
| `cpu_peak.c` | any x86 laptop | measures FMA peak (1 core / all cores), the AMX BF16 peak if the CPU has AMX, STREAM-triad bandwidth, and read bandwidth at working-set sizes from 16 KB to 512 MB, which shows the cache staircase |
| `roofline.py` | anywhere | rooflines from measured roofs + kernel results; whole-layer and per-op views, multiple precision ceilings |
| `cuda/peak.cu` | T4 | the GPU's real roofs: FP32 FMA, FP16 tensor core (WMMA), DRAM copy |
| `cuda/gemm.cu` | T4 | GEMM ladder on the layer's own shapes: naive → smem tiling → register tiling → tensor cores, vs cuBLAS |
| `../tools/cuda_check.sh` | laptop, no GPU | compiles CUDA for sm_75 with clang + ptxas: catches errors and shows registers/spills before you burn GPU quota |

Measured on the dev VM (Intel Xeon, AVX-512 + AMX, 4 cores), from `make cpu-peak` (the session the Layer 2 tables
come from):

```
peak fp32: 1 thread 224.5 GFLOP/s, 4 threads 809.4 GFLOP/s
triad bw:  1 thread 15.3 GB/s,     4 threads 41.7 GB/s
AMX bf16:  4 threads 12.78 TFLOP/s (ridge 307 FLOP/byte)
read bw @ 16-32 KiB (L1): 244 GB/s   128 KiB-1 MiB (L2): 144 GB/s   4-64 MiB (L3): 28 GB/s   512 MiB (DRAM): 15 GB/s
```

These move between sessions on a shared VM: the first session measured 683 GFLOP/s FP32 and 34 GB/s. Always put a
result on the roofline measured in the *same* session.

## Status

- [x] CPU roofs measured (FP32 vector and AMX BF16); roofline of every C version of the layer (Layer 2), see
  `../results/roofline_cpu.png`
- [x] T4 GEMM ladder + peak microbenchmarks written; compile-clean for sm_75 (no spills)
- [ ] **Run `make gpu` on Kaggle** and commit `results/T4_*.json` + the plot. *Not run yet: the dev machine
  has no GPU.* The kernels check themselves against cuBLAS and print `WRONG` if they disagree.
- [ ] Nsight Compute on `k2_regtile` and `k3_wmma` (see exercises)
- [ ] CUDA flash-attention kernel for the layer (the proof project's GPU attention)

## The GEMM ladder: what each step should teach you

Predict each number *before* you run it, then explain the gap.

1. **k0_naive.** One thread per output. B and C accesses are coalesced (threadIdx.x walks columns), and A is a warp-wide
   broadcast. It's still memory-bound: every FMA needs a fresh value of B from L2/DRAM, so the *achieved* intensity is
   ~0.25 FLOP/B even though the problem's intensity is ~190.
2. **k1_smem.** 32 × 32 tiles in shared memory: each global element is loaded once per tile and reused 32 times.
   The bottleneck moves to shared-memory bandwidth (1 smem load per FMA).
3. **k2_regtile.** Each thread keeps an 8 × 8 block of C in registers: 16 smem loads feed 64 FMAs. This is the same
   idea as the CPU microkernel in Layer 2 v3. ptxas reports **149 registers/thread**, so only one 256-thread block fits
   per SM (65,536 registers / (149 × 256)). That's 8 warps per SM, 25% occupancy. Is that a problem? (Answer it with
   Nsight Compute: look at "issue slots busy" and stall reasons, not just occupancy.)
4. **k3_wmma.** FP16 inputs on tensor cores with FP32 accumulation. The compute roof moves from 8.1 to 65 TFLOP/s, so a
   kernel that was compute-bound can become memory- or latency-bound. Plot it against the right ceiling.
5. **cuBLAS.** The vendor reference. Your target for the proof project is a stated percentage of it, with the
   roofline explaining the rest.

## Exercises (do them, they are the point)

1. Explain the CPU read-bandwidth staircase: why ~267 → 175 → 20 → 11 GB/s, and where each cliff sits relative to the
   cache sizes in `lscpu`.
2. In `cpu_peak.c`, change `NCHAIN` from 12 to 1, 2, 4, 8. Plot GFLOP/s vs chains and derive the FMA latency and
   throughput from the curve (Little's law).
3. `k2_regtile` has a bank conflict on the transposed store into `As`. Find it with Nsight Compute
   (`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st`), fix it (vector loads, or a padded/swizzled layout), and
   measure the change.
4. Put `k3_wmma` on the roofline with *measured* L2 bandwidth as a second memory ceiling (hierarchical roofline).
   Which ceiling is it closest to?

## Resources

- Onur Mutlu, *Computer Architecture* (ETH Zürich, YouTube): caches, memory hierarchy, pipelining, GPUs.
  Do the lectures on caches and on GPU architecture first.
- Hennessy & Patterson, *Computer Architecture: A Quantitative Approach*: chapter 2 (memory hierarchy) and chapter 4
  (data-level parallelism: vector, SIMD, GPU).
- Williams, Waterman, Patterson, *Roofline: An Insightful Visual Performance Model* (CACM 2009). Read the original.
