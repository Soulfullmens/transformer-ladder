# Layer 2 log: one transformer layer in C, 63.4 s → 42.8 ms (1,481×)

**Goal:** speed up a C program 100× and record every step. **Result:** 1,481× over the textbook version on the same
machine, same compiler flags, same answer (max error ≤ 4.4e-6 against a float64 reference).

![speedup by version](../results/speedup_cpu.png)

**The program.** One GPT-2-small decoder layer: T = 1024 tokens, d = 768, 12 heads, MLP width 3072, fp32.
That is 16.2 GFLOP and 110 MB of compulsory DRAM traffic per forward pass (`python spec/layer.py`).

**The machine.** A 4-core cloud VM (Intel Xeon @ 2.3 GHz, AVX-512, 48 KB L1d and 2 MB L2 per core).
Its measured roofs (`make cpu-peak`): **683 GFLOP/s** FP32 on 4 cores (155 on one),
**33.7 GB/s** DRAM triad. The ridge point is 20 FLOP/byte. Every matmul in the layer sits at 100–190 FLOP/byte,
far right of the ridge, so the layer is **compute-bound**. The goal is FLOP/s, and DRAM bandwidth is not the limit.

**How to measure.** `make l2`. Each version is timed by `bench.c`: one warm-up run, then the best of
repeated runs within a 3 s budget (v0 and v1 are too slow to repeat, so they get a single run). This VM is shared, and the
same binary varies **~15–25% between invocations**: v4 and v5 have identical attention code but measured 18.8 ms and
33.9 ms in the same session. Treat differences under ~1.3× between neighbouring runs as noise.

| version | time | vs v0 | GFLOP/s | % of 4-core roof | what changed |
|---|---:|---:|---:|---:|---|
| v0_naive | 63,400 ms | 1× | 0.26 | 0.04% | textbook |
| v1_loop_order | 2,215 ms | 29× | 7.3 | 1.1% | i-k-j loop order |
| v2_blocked | 855 ms | 74× | 18.9 | 2.8% | cache blocking |
| v3_microkernel | 455 ms | 139× | 35.6 | 5.2% | packing + 12×32 AVX-512 register tile |
| v4_flash_attn | 194 ms | 326× | 83.3 | 12.2% | flash-style causal attention |
| v5_fused | 170 ms | 374× | 95.4 | 14.0% | fused epilogues, vector GELU |
| v6_openmp | **42.8 ms** | **1,481×** | **378** | **55%** | 4 cores |

Per-op times (ms) from the same run. **Bold** is the biggest op, which is what the next step went after:

| version | ln1 | qkv | attention | attn_out+res | ln2 | fc1+gelu | fc2+res |
|---|---:|---:|---:|---:|---:|---:|---:|
| v0 | 3.0 | 3,039 | 1,171 | 702 | 1.2 | **31,113** | 27,371 |
| v1 | 1.3 | 452 | 369 | 138 | 1.8 | **668** | 585 |
| v2 | 1.3 | 129 | **281** | 41 | 1.3 | 238 | 164 |
| v3 | 1.3 | 34 | **273** | 11 | 1.2 | 95 | 39 |
| v4 | 1.3 | 32 | 19 | 10 | 1.2 | **94** | 37 |
| v5 | 1.5 | 32 | 34* | 11 | 1.3 | **49** | 41 |
| v6 | 0.4 | 8.4 | 5.9 | 3.3 | 0.3 | **12.7** | 11.8 |

\* same code as v4; run-to-run noise.

---

## v0: textbook (63.4 s, 0.26 GFLOP/s)

`v0_naive.c`. Matmul is the i-j-k loop, attention builds the full 12 × 1024 × 1024 score matrix (48 MB) including the
masked half, and each op is its own pass. It's compiled with `-O3 -march=native` like every later version, so the
baseline isn't handicapped.

**What the profile says.** fc1 (4.9 GFLOP) takes **31.1 s** while qkv (3.6 GFLOP, same loop) takes **3.0 s**. That's
a 7.6× gap per FLOP for identical code. The inner loop walks down a column of W, with a stride of N floats:

| op | N | stride | stride mod 4096 |
|---|---:|---:|---:|
| qkv | 2304 | 9,216 B | 1,024 |
| fc1 | 3072 | 12,288 B | **0** |
| fc2 | 768 | 3,072 B | 3,072 |

The L1 is 48 KB and 12-way set-associative: 64 sets × 64 B lines, so the set index comes from address bits 6–11.
A stride that is a multiple of 4,096 B maps **every** element of the column to the **same set**. Only 12 of the 768
cache lines the column touches can be resident, so each line is evicted before the next `j` could reuse it (it holds
the next 15 columns' values). qkv's stride spreads over 4 sets, which is still bad but 4× less so. fc2 is in between,
and it also walks a 3,072-row column (9.4 MB) that is larger than L2.

**Lesson:** cache *associativity*, not just capacity. Power-of-two strides are a classic trap. Padding the leading
dimension (N = 3072 → 3088) would be a 1-line fix, but changing the loop order fixes the cause.

## v1: loop order (2.2 s, 29×)

`diff v0_naive.c v1_loop_order.c`. i-j-k becomes i-k-j: for each `A[i,k]`, add `A[i,k] · W[k, :]` to `C[i, :]`.
Both inner-loop streams are now unit-stride rows, every fetched cache line is used in full, and GCC vectorizes the
inner loop into 16-wide AVX-512 FMAs. The same reorder applies to attention's P·V loop.

**Why it isn't faster still.** Each inner iteration does one load of W, one load and one store of C, per FMA.
That's 3 memory ops per 2 FLOP. The core can issue 2 loads + 1 store per cycle, so the loop is **load/store-bound**
at ~1 vector FMA per cycle at best. Worse, a row of C (up to 12 KB) plus a row of W don't stay in L1 across `k`,
and W (2.4–9.4 MB) is re-streamed from L3/DRAM for every one of the 1,024 rows of A.

## v2: cache blocking (855 ms, 74×)

Tile the three loops: a 32 × 256 tile of C (32 KB, fits L1) is updated by a 128 × 256 tile of W (128 KB, fits L2),
which is reused by 32 rows of A before moving on. A sweep of six tile shapes (MB/NB/KB from 8/1024/256 to 64/256/64)
gave 873–1,250 ms, a plateau within the noise band, so the choice doesn't matter much once tiles fit.

**Still load/store-bound:** blocking cut the *distance* to the data (DRAM → L1/L2), not the *number* of loads per FMA.
Attention (281 ms, untouched since v1) is now the biggest op, but the matmuls together are still 2× larger, so v3
continues on matmul.

## v3: packing + register-blocked microkernel (455 ms, 139×)

This is the BLIS/GotoBLAS structure, the most important idea in dense linear algebra performance.

- **Register blocking.** A 12 × 32 tile of C lives in 24 zmm registers for the whole K loop. Each k step does 2 vector
  loads of W and 12 broadcasts of A for **24 FMAs**: 0.6 memory ops per FMA instead of 3. 12 × 32 is chosen so that
  24 accumulators + 2 W vectors + 1 broadcast fit the 32 AVX-512 registers.
- **Packing.** Copy a KC × NC block of W and an MC × KC block of A into the exact order the microkernel reads them, so it
  streams contiguous memory with no TLB or associativity surprises. KC = 256 keeps one W micro-panel (32 KB) in L1,
  MC = 144 keeps the A block (144 KB) in L2, and NC = 3072 keeps the W block (3 MB) in L3.
- **Checked the assembly** (`gcc -S`): the inner loop is exactly 12 `vbroadcastss` + 24 `vfmadd231ps` + 2 loads, with no
  spills.

The matmuls now run at 100–125 GFLOP/s, **65–80% of one core's 155 GFLOP/s peak**. A KC/MC sweep (96–384 / 72–240)
was flat within noise. Attention at 273 ms is now **60% of the runtime**: Amdahl's law says matmul work is done for now.

## v4: flash-style attention (194 ms, 326×)

v3's attention computed all 1,024 × 1,024 scores per head and then masked half of them away. It wrote and re-read a
48 MB score matrix (24× L2), called scalar `expf` 12.6 M times, and ran scalar dot products. The new version:

- **Causal skipping:** only key blocks up to the diagonal are visited, which halves the FLOPs.
- **Online softmax** (FlashAttention): keep a running max `m` and sum `l` per query row. When a new key block raises the
  max, rescale the accumulated output by `exp(m_old − m_new)`. Scores never leave registers/L1, and the T×T matrix
  is never stored.
- **Register blocking again:** 4 query rows × 64 keys = 16 zmm accumulators for QKᵀ (K is transposed once per head so
  a key block row is contiguous), and 4 rows × 64 head-dims = 16 zmm for P·V.
- **Vector exp:** 2ⁿ · p(f) with a degree-6 polynomial and `vscalefps`, ~1e-7 relative error. Inputs are clamped so
  `exp(−inf)` gives 0, not NaN.

Attention: 273 → 19 ms (**14×**), about 87 GFLOP/s on one core.

## v5: fused epilogues (170 ms, 374×)

The profile now shows fc1+gelu at 94 ms, of which **~45 ms is GELU**: 3.1 M scalar `tanhf` calls, as long as the
4.9 GFLOP matmul itself. Every bias, GELU and residual add was also a separate pass over a T × N matrix. Now the
microkernel applies them while the C tile is still in registers:

- first K block: `C = bias + A·W` (no bias-init pass)
- last K block: `C = GELU(C)` or `C = C + residual`

GELU is vectorized as `x / (1 + exp(−2u))`, which equals `0.5x(1 + tanh u)`, reusing the vector exp.
fc1+gelu went from 94 to 49 ms.

## v6: four cores (42.8 ms, 1,481×)

- **Matmul:** threads cooperatively pack the shared W block (one 32-column strip each), then split C into
  (144-row block × column group) tasks, 32 tasks for 4 threads, scheduled dynamically. Each thread packs its own A.
- **Attention:** K is transposed for all heads in parallel, then (head, 4-row block) pairs are scheduled dynamically,
  because with a causal mask the last query row attends to 1,024 keys and the first to one.
- **LayerNorm:** rows in parallel.

v5 → v6 is **3.96×** on 4 cores, nearly linear: the per-op work is compute-bound and the tasks are balanced.

## Where it stands on the roofline

![CPU roofline](../results/roofline_cpu.png)

| op (v6) | FLOP/byte | GFLOP/s | % of attainable | bound |
|---|---:|---:|---:|---|
| qkv | 184 | 433 | 63% | compute |
| fc2+res | 171 | 408 | 60% | compute |
| fc1+gelu | 193 | 382 | 56% | compute |
| attn_out+res | 103 | 369 | 54% | compute |
| attention | 131 | 279 | 41% | compute |
| ln1 / ln2 | 1.0 | 17–19 | 51–56% | memory |

The whole layer runs at **55% of the 4-core FMA roof**.

## What is left (do these yourself, this is the learning)

1. **Find where the other 37–45% goes in the matmuls.** Use `perf stat -e cycles,instructions,L1-dcache-load-misses`
   on a real (non-VM) Linux machine, or `perf record` + `perf annotate` on the microkernel. Suspects: the redundant
   A packing in v6 (each A block is packed once per column group), C tile loads/stores per K block, no software
   prefetch of the next W micro-panel, and AVX-512 frequency drop on 4 busy cores.
2. **Attention at 41%.** QKᵀ blocks are recomputed for every 4 query rows. Try 8 or 12 rows per step (more reuse of
   each K-block load), and fuse the transpose of K into the QKV matmul's epilogue.
3. **LayerNorm is memory-bound and ran at ~50% of DRAM bandwidth.** It's one pass to read x and one to write
   the result. Fuse LN into the next matmul's A-packing step: the normalized row is only ever consumed there.
4. **Lower precision.** bf16 halves the bytes and, on CPUs with AMX or AVX512-BF16, multiplies the compute roof.
   This is the CPU version of what Layer 1 does on the T4 with tensor cores.
