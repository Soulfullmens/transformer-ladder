# Layer 3b: training the layer on several processes (data parallelism)

Layer 3 built a ring all-reduce. This is what it's for. Here the layer is **trained**: several processes each hold a
full copy of the weights, each runs forward and backward on its own slice of the batch, and they average their
gradients with our ring before every optimizer step. That is what PyTorch `DistributedDataParallel` does, written
out in C, with every cost measured.

```bash
make gradcheck     # C backward pass vs the float64 NumPy backward
make dp            # all experiments below (~10 min on 4 cores) -> results/L3b_*.json, results/L3b_training.png
```

![training](../results/L3b_training.png)

## What was built

| Piece | File | Checked by |
|---|---|---|
| Backward pass, float64 reference | `spec/layer.py: backward()` | finite differences (max error 6e-6) |
| Backward pass in C (float32) | `layer_train.h` | `gradcheck.c` vs the NumPy golden file: every gradient within 1.1e-6 relative |
| Ring split into its two halves | `L3_allreduce/ring.h` | the exact-sum check in `ring_mpi.c` |
| Data-parallel training, 3 modes | `dp_train.c` | P = 1, 2, 4 give the same loss curve; all ranks end with identical weights |

The C backward reuses the packed-matmul design of L2 v5 (12 × 32 register tile, packed panels), generalised to
strided operands, because a backward pass multiplies by transposes: `dX = dY·Wᵀ`, `dW = Xᵀ·dY`. On one core,
T = 256: forward 56 ms (69 GFLOP/s), backward 75 ms (103 GFLOP/s).

The task is **distillation**: a fixed random "teacher" layer produces targets, and the "student" learns to match it
(0.5 × mean squared error). Inputs come from a counter-based RNG keyed by (step, global sample index), so the global
batch is the same whatever the number of processes is.

## The three ways to handle gradients

1. **allreduce**: backward pass, then all-reduce the whole 28 MB gradient, then every rank runs AdamW on all 7.1 M
   weights. Plain DDP.
2. **allreduce+overlap**: the backward pass finishes gradients from the last layer to the first. Each time ≥ 4 MB
   is ready, a communication thread starts all-reducing that bucket while the main thread keeps computing. This is
   DDP's bucketing.
3. **zero1+overlap**: an all-reduce is a reduce-scatter followed by an all-gather. After the reduce-scatter, each rank
   already has the finished gradient for 1/P of the weights. So it runs AdamW on only that 1/P, and the all-gather
   then shares updated *weights* instead of gradients. The bytes on the wire are the same, and the optimizer work is
   divided by P. This is **ZeRO stage 1** (DeepSpeed, PyTorch FSDP).

## Results (4-core Xeon VM, 1 thread per rank, median of 3 runs)

**Correctness.** Batch 4 trained as 1×4, 2×2 and 4×1 gives the same loss curve to 5e-9 relative, which is float
summation order. All ranks end with bit-identical weights.

**Weak scaling, 1 sample per rank, efficiency at 4 ranks vs 4 × one rank:**

| | T = 256 (compute-heavy) | T = 64 (communication-heavy) |
|---|---|---|
| allreduce | 4,660 tokens/s (80%) | 2,481 (80%) |
| allreduce+overlap | 3,973 (68%) | 2,053 (66%) |
| **zero1+overlap** | **5,112 (88%)** | **2,669 (86%)** |

## What the numbers say

- **The ring itself is cheap here.** Reducing 28 MB takes 7–13 ms against a 175 ms step. At P = 4 the larger
  cost in plain allreduce is *imbalance*: 37 ms of waiting at the barrier for the slowest rank on a noisy shared VM.
  That is why `comm_exposed` is split into `imbalance` + `comm_busy` in the JSON.
- **Overlap hides communication, but on a CPU it isn't free.** With overlap, exposed communication drops from
  10.6 ms to 0.3 ms (P = 2, T = 256). But the backward pass slows from 79 to 90 ms, and at P = 4 from 76 to 141 ms.
  On a CPU, "communication" means cores copying and adding memory: the comm thread competes with compute for cores
  (4 ranks + 4 comm threads on 4 cores) and for memory bandwidth. On a GPU cluster, copy engines and RDMA NICs move
  the bytes without taking compute units, which is why the same trick pays off there. On this machine overlap
  helps only where there are spare cores (P = 2, T = 64: +11%).
- **ZeRO-1 is the clear win.** AdamW over 7.1 M weights costs 32 ms per step, more than all the communication. Sharding
  it cuts that to 16.5 ms (P = 2) and 8 ms (P = 4), for an extra weight all-gather of 3.4–8 ms. It wins at every
  P > 1 and both T. Lesson: profile before optimizing. The obvious target (communication) was not the biggest cost.
- At T = 64 the step is small, so fixed costs dominate: AdamW is 40% of a single-rank step. That is why ZeRO-1
  scales best there.

## Limits (so these numbers aren't over-read)

- One shared 4-core VM; all "network" traffic is shared memory through OpenMPI. On real nodes, bandwidth and
  latency between ranks are far worse, and overlap matters much more.
- One thread per rank and float32 throughout. The fast AMX/BF16 kernels of L2 v7/v8 are forward-only.
- ZeRO-1 here shards the optimizer *work*. The Adam moment buffers are still allocated in full on every rank, though
  each rank only touches its 1/P (a real implementation would store only that 1/P).
- Attention keeps the T × T probability matrix per head for the backward pass (3 MB per sample at T = 256), unlike
  FlashAttention's recompute.
