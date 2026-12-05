# Layer 3: multi-GPU and interconnect

**Learn:** collectives (all-reduce), NCCL, MPI, RDMA, NVLink.
**Build:** your own ring all-reduce, and benchmark it against NCCL.

## The algorithm in one paragraph

All-reduce leaves every rank with the elementwise sum of everyone's buffer. The **ring** algorithm splits the buffer
into P chunks and runs two phases of P−1 steps around a ring. In **reduce-scatter**, each step sends one chunk
right and adds the chunk received from the left, so after P−1 steps each rank owns one fully-summed chunk.
In **all-gather**, the finished chunks travel around once more. Each rank sends `2(P−1)/P × N` bytes, which is
the lower bound and is independent of P. That is why NCCL reports **bus bandwidth** `busbw = N/t × 2(P−1)/P`: for a
bandwidth-optimal algorithm it equals the link bandwidth whatever P is, so it is the number to compare.

## What is here

| file | runs on | what it does |
|---|---|---|
| `ring_mpi.c` | any laptop (OpenMPI) | ring all-reduce from `MPI_Sendrecv`, vs a naive reduce-to-root, vs `MPI_Allreduce` |
| `ring_cuda.cu` | 2+ GPUs (Kaggle T4 ×2), or 1 GPU with virtual ranks | ring over CUDA streams + events, in copy mode (`cudaMemcpyPeerAsync` + add kernel) and P2P mode (receiver reads peer memory directly), vs `ncclAllReduce` |
| `plot.py` | anywhere | bus bandwidth vs message size |

Every run checks the result exactly: rank r contributes `(r+1)·(i mod 13)`, so the sum is a small integer and
float `==` is valid.

## Results so far: 4 MPI ranks on one 4-core VM

![MPI all-reduce](../results/L3_mpi_4ranks.png)

| message | ring | naive (root) | MPI_Allreduce |
|---:|---:|---:|---:|
| 256 KB | 3.8 GB/s | 1.3 | 3.2 |
| 4 MB | 4.2 GB/s | 1.2 | 3.6 |
| 256 MB | 1.9 GB/s | 0.6 | 1.5 |

*(bus bandwidth, best of 3–50 repetitions per size, from `results/L3_mpi_4ranks.json`; a second full run differed by
~10–25%, VM noise)*

What this shows, and what it doesn't:
- The hand-written ring is correct at every size and tracks the library's `MPI_Allreduce`, which also uses a ring or
  similar schedule for large messages. It is **2.5–3.5× faster than the naive root** at large sizes, because the root
  must receive and send `(P−1)·N` bytes while the ring spreads the load evenly.
- These "links" are shared-memory copies between processes on one machine. Bandwidth peaks at 256 KB–4 MB, where
  buffers still fit in the 2 MB-per-core L2, and drops when they spill to DRAM. That's a memory-hierarchy effect from
  Layer 1, not a network one. A real interconnect result needs real links: the GPU run below.

## Status

- [x] Ring all-reduce over MPI, verified, benchmarked vs naive and `MPI_Allreduce`
- [x] Ring all-reduce over CUDA (copy + P2P modes) vs NCCL, compile-clean for sm_75
- [ ] **Run on Kaggle "GPU T4 ×2"**: `make gpu`. On one T4: `bin/ring_cuda out.json 4` (virtual ranks)
  checks correctness. Report whether the two T4s have peer access (`cudaDeviceCanAccessPeer`). On many cloud VMs
  they don't, and copies are staged through host memory over PCIe, which is ~12 GB/s at best.
- [ ] Pipeline each chunk into segments so the copy of segment k+1 overlaps the add of segment k. This is the
  biggest single gap to NCCL at large sizes.
- [ ] Data-parallel step of the transformer layer: run the layer's backward on 2 GPUs, all-reduce the weight gradients
  (7.1 M parameters = 28 MB in fp32) with your ring, overlap it with compute, and measure scaling efficiency.
- [ ] Tensor parallelism (Megatron-style) for the MLP: split W1 by columns and W2 by rows, so one all-reduce per MLP.

## Exercises

1. Derive the ring's time model `t(N) = 2(P−1)·α + 2(P−1)/P · N/β` (α latency per step, β link bandwidth).
   Fit α and β to your MPI and GPU results. At what N does latency stop dominating?
2. Why does NCCL beat a plain ring at small messages? Read the NCCL docs on the LL/LL128/Simple protocols and on tree
   all-reduce. Then measure: at which size does your ring reach 50% of NCCL's busbw?
3. With only 2 GPUs, ring = "swap halves, add, swap back". What changes at 8 GPUs with NVLink? Read the DGX topology
   diagram and work out the rings NCCL would build.

## Resources

- *How to Scale Your Model* (Austin et al., Google DeepMind; free online). Read the chapters on collectives and on
  sharding a transformer.
- NCCL documentation: collective operations, environment variables (`NCCL_DEBUG=INFO` shows the rings it builds),
  and the nccl-tests `busbw` definition (`doc/PERFORMANCE.md` in nccl-tests).
- Victor Eijkhout, *Introduction to High Performance Scientific Computing* (free): the MPI and collectives chapters.
- Patarasuk & Yuan, *Bandwidth Optimal All-reduce Algorithms for Clusters of Workstations* (2009): the ring proof.
