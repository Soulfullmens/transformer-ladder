# Layer 2 log: one transformer layer in C, 48.6 s → 10.4 ms (4,691×)

**Goal:** speed up a C program 100× and record every step. **Result:** 1,218× in FP32 on the CPU's vector units
(v6), then **4,691×** after moving the matrix work onto the CPU's built-in matrix engine (AMX) in BF16 (v8). Same
machine, same compiler flags; every version is checked against a float64 reference (max error ≤ 4.4e-6 in FP32,
6.4e-3 in BF16).

![speedup by version](../results/speedup_cpu.png)

**The program.** One GPT-2-small decoder layer: T = 1024 tokens, d = 768, 12 heads, MLP width 3072.
That is 16.2 GFLOP and 110 MB of compulsory DRAM traffic per forward pass in FP32 (`python spec/layer.py`).

**The machine.** A 4-core cloud VM: Intel Xeon @ 2.3 GHz (CPUID model 173), AVX-512, AMX, 48 KB L1d and 2 MB L2 per
core. Its measured roofs (`make cpu-peak`, same session as the timings below):

| roof | measured | ridge point |
|---|---:|---:|
| FP32 vector FMA (AVX-512), 4 cores | 809 GFLOP/s | 19 FLOP/byte |
| BF16 matrix engine (AMX), 4 cores | 12,780 GFLOP/s | 307 FLOP/byte |
| DRAM (STREAM triad) | 41.7 GB/s | |

The peaks themselves move between sessions (the FP32 roof measured 683, 692 and 809 GFLOP/s on different days),
so every table here comes from **one session**, re-run end to end. In FP32 every matmul sits at 100–190 FLOP/byte,
far right of the 19 FLOP/byte ridge: the layer is **compute-bound**. On AMX the ridge moves to 307, and the layer's
ops (205–390 FLOP/byte in BF16) land **right at the ridge**. Making compute 16× faster turned memory traffic back
into a limit (see v7/v8).

**How to measure.** `make l2`. `bench.c` times each version in-process: one warm-up run, then the best of repeated
runs within a 3 s budget (v0 and v1 are too slow to repeat). Then `make` runs that whole process **3 times** and keeps
the **median** (`median.py`); all three times are in `results/L2_*.json` under `process_runs_seconds`. This shared VM
varies 5–35% between processes (v5: 151, 154, 206 ms), so treat differences under ~1.3× as noise.

| version | time | vs v0 | GFLOP/s | % of roof | what changed |
|---|---:|---:|---:|---:|---|
| v0_naive | 48,618 ms | 1× | 0.33 | 0.04% | textbook |
| v1_loop_order | 1,451 ms | 34× | 11.2 | 1.4% | i-k-j loop order |
| v2_blocked | 1,133 ms | 43× | 14.3 | 1.8% | cache blocking |
| v3_microkernel | 444 ms | 109× | 36.4 | 4.5% | packing + 12×32 AVX-512 register tile |
| v4_flash_attn | 188 ms | 259× | 86.1 | 10.6% | flash-style causal attention |
| v5_fused | 154 ms | 316× | 105 | 13.0% | fused epilogues, vector GELU |
| v6_openmp | 39.9 ms | 1,218× | 406 | **50%** of FP32 | 4 cores |
| v7_amx | 13.3 ms | 3,666× | 1,221 | 10% of AMX | matmuls on AMX, BF16 |
| v8_amx_attention | **10.4 ms** | **4,691×** | **1,562** | **13%** of AMX | attention on AMX; Q/K/V packed by the QKV epilogue |

% of roof is against the roof the version runs on: FP32 vector FMA for v0–v6, AMX for v7–v8.

Per-op times (ms) from the same runs. **Bold** is the biggest op, which is what the next step went after:

| version | ln1 | qkv | attention | attn_out+res | ln2 | fc1+gelu | fc2+res |
|---|---:|---:|---:|---:|---:|---:|---:|
| v0 | 3.5 | 2,850 | 1,332 | 640 | 1.4 | 20,306 | **23,485** |
| v1 | 1.2 | 253 | 255 | 61 | 1.3 | **461** | 418 |
| v2 | 1.6 | 226 | 282 | 67 | 1.3 | **321** | 235 |
| v3 | 1.2 | 32 | **273** | 10 | 1.1 | 92 | 35 |
| v4 | 1.2 | 29 | 18 | 10 | 1.1 | **93** | 37 |
| v5 | 1.2 | 30 | 26 | 10 | 1.1 | **45** | 41 |
| v6 | 0.4 | 8.0 | 5.8 | 3.0 | 0.4 | 11.0 | **11.4** |
| v7 | 0.2 | 1.4 | **5.7** | 0.6 | 0.2 | 2.2 | 3.0 |
| v8 | 0.2 | 1.9 | 2.4 | 0.6 | 0.2 | 2.2 | **2.8** |

---

## v0: textbook (48.6 s, 0.33 GFLOP/s)

`v0_naive.c`. Matmul is the i-j-k loop, attention builds the full 12 × 1024 × 1024 score matrix (48 MB) including the
masked half, and each op is its own pass. It's compiled with `-O3 -march=native` like every later version, so the
baseline isn't handicapped.

**What the profile says.** fc1 (4.9 GFLOP) takes **20.3 s** while qkv (3.6 GFLOP, same loop) takes **2.85 s**. That's
a 5.3× gap per FLOP for identical code (7.6× in the first session's run). The inner loop walks down a column of W, with a stride of N floats:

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

## v1: loop order (1.45 s, 34×)

`diff v0_naive.c v1_loop_order.c`. i-j-k becomes i-k-j: for each `A[i,k]`, add `A[i,k] · W[k, :]` to `C[i, :]`.
Both inner-loop streams are now unit-stride rows, every fetched cache line is used in full, and GCC vectorizes the
inner loop into 16-wide AVX-512 FMAs. The same reorder applies to attention's P·V loop.

**Why it isn't faster still.** Each inner iteration does one load of W, one load and one store of C, per FMA.
That's 3 memory ops per 2 FLOP. The core can issue 2 loads + 1 store per cycle, so the loop is **load/store-bound**
at ~1 vector FMA per cycle at best. Worse, a row of C (up to 12 KB) plus a row of W don't stay in L1 across `k`,
and W (2.4–9.4 MB) is re-streamed from L3/DRAM for every one of the 1,024 rows of A.

## v2: cache blocking (1.13 s, 43×)

Tile the three loops: a 32 × 256 tile of C (32 KB, fits L1) is updated by a 128 × 256 tile of W (128 KB, fits L2),
which is reused by 32 rows of A before moving on. A sweep of six tile shapes (MB/NB/KB from 8/1024/256 to 64/256/64)
gave 873–1,250 ms in the first session, a plateau within the noise band, so the choice doesn't matter much once tiles
fit. The v1 → v2 step is the least stable result in this log: 2.6× in the first session, 1.3× in this one. v1's
speed depends on how much of W the shared L3 happens to keep, which depends on what the VM's neighbours are doing;
v2 depends on it much less. On a dedicated machine, run both under `perf stat -e LLC-load-misses` to see the difference
directly.

**Still load/store-bound:** blocking cut the *distance* to the data (DRAM → L1/L2), not the *number* of loads per FMA.
Attention (282 ms, untouched since v1) is now the biggest single op, but the matmuls together are 3× larger, so v3
continues on matmul.

## v3: packing + register-blocked microkernel (444 ms, 109×)

This is the BLIS/GotoBLAS structure, the most important idea in dense linear algebra performance.

- **Register blocking.** A 12 × 32 tile of C lives in 24 zmm registers for the whole K loop. Each k step does 2 vector
  loads of W and 12 broadcasts of A for **24 FMAs**: 0.6 memory ops per FMA instead of 3. 12 × 32 is chosen so that
  24 accumulators + 2 W vectors + 1 broadcast fit the 32 AVX-512 registers.
- **Packing.** Copy a KC × NC block of W and an MC × KC block of A into the exact order the microkernel reads them, so it
  streams contiguous memory with no TLB or associativity surprises. KC = 256 keeps one W micro-panel (32 KB) in L1,
  MC = 144 keeps the A block (144 KB) in L2, and NC = 3072 keeps the W block (3 MB) in L3.
- **Checked the assembly** (`gcc -S`): the inner loop is exactly 12 `vbroadcastss` + 24 `vfmadd231ps` + 2 loads, with no
  spills.

The matmuls now run at 115–140 GFLOP/s, **50–60% of one core's measured peak** (224 GFLOP/s in this session; 155 in
the first, the core's clock varies). A KC/MC sweep (96–384 / 72–240) was flat within noise. Attention at 273 ms is now
**62% of the runtime**: Amdahl's law says matmul work is done for now.

## v4: flash-style attention (188 ms, 259×)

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

Attention: 273 → 18 ms (**15×**), about 91 GFLOP/s on one core.

## v5: fused epilogues (154 ms, 316×)

The profile now shows fc1+gelu at 93 ms, of which **~48 ms is GELU**: 3.1 M scalar `tanhf` calls, as long as the
4.9 GFLOP matmul itself. Every bias, GELU and residual add was also a separate pass over a T × N matrix. Now the
microkernel applies them while the C tile is still in registers:

- first K block: `C = bias + A·W` (no bias-init pass)
- last K block: `C = GELU(C)` or `C = C + residual`

GELU is vectorized as `x / (1 + exp(−2u))`, which equals `0.5x(1 + tanh u)`, reusing the vector exp.
fc1+gelu went from 93 to 45 ms.

## v6: four cores (39.9 ms, 1,218×)

- **Matmul:** threads cooperatively pack the shared W block (one 32-column strip each), then split C into
  (144-row block × column group) tasks, 32 tasks for 4 threads, scheduled dynamically. Each thread packs its own A.
- **Attention:** K is transposed for all heads in parallel, then (head, 4-row block) pairs are scheduled dynamically,
  because with a causal mask the last query row attends to 1,024 keys and the first to one.
- **LayerNorm:** rows in parallel.

v5 → v6 is **3.86×** on 4 cores, nearly linear: the per-op work is compute-bound and the tasks are balanced.

| op (v6, FP32) | FLOP/byte | GFLOP/s | % of attainable | bound |
|---|---:|---:|---:|---|
| qkv | 184 | 451 | 56% | compute |
| fc1+gelu | 193 | 443 | 55% | compute |
| fc2+res | 171 | 425 | 53% | compute |
| attn_out+res | 103 | 399 | 49% | compute |
| attention | 131 | 286 | 35% | compute |
| ln1 / ln2 | 1.0 | 16–18 | 38–43% | memory |

The whole layer runs at **50% of the 4-core FP32 FMA roof**. That is where an FP32 CPU implementation usually ends.
The next 4× needs different hardware, and this CPU has it built in.

## v7: the matrix engine (13.3 ms, 3,666×)

This Xeon has **AMX** (Advanced Matrix Extensions): per core, 8 *tile* registers of 16 rows × 64 bytes and a unit
that multiplies a 16×32 BF16 tile by a 32×16 BF16 tile into a 16×16 FP32 tile in **one instruction** (`TDPBF16PS`,
16,384 FLOP). It is the CPU's version of a GPU tensor core. `make cpu-peak` measures it at **12.8 TFLOP/s**,
16× the FP32 vector roof. v7 moves the four matmuls onto it:

- **BF16 inputs, FP32 accumulation.** BF16 is FP32 with the mantissa cut from 23 to 7 bits: same range, ~3
  significant digits. The error against the float64 reference grows from 1e-6 to **6.4e-3**. That is the same trade
  every GPU makes with FP16/BF16 tensor cores, and it's why `bench.c` accepts a per-version tolerance (5e-2 here).
- **Weights packed once, at load time,** into AMX's VNNI layout (pairs of K-rows interleaved, so one 64-byte tile row
  holds 16 columns × 2 K values). Weights never change between calls, so this costs nothing per forward pass. It's what
  oneDNN and cuBLASLt do with "pre-packed weights".
- **Activations need no packing:** a row-major BF16 matrix is already a valid A tile, loaded with a stride.
- **Producers write BF16.** LayerNorm emits BF16, and fc1's epilogue emits GELU output in BF16, so matmul inputs never
  exist in FP32.
- **Microkernel:** each 32×32 block of C is 2×2 accumulator tiles; per 32-wide K step it loads 2 A tiles + 2 B tiles
  and issues 4 `TDPBF16PS`. That uses all 8 tile registers.
- **Setup quirk:** Linux keeps AMX state off until a process asks for it (`arch_prctl(ARCH_REQ_XCOMP_PERM)`), and
  each thread must load a tile configuration before its first tile instruction.

The matmuls jump from ~440 to **1,600–2,600 GFLOP/s**. Attention is still the FP32 v6 code and now takes **5.7 of the
13.3 ms (43%)**. Amdahl again.

## v8: attention on the matrix engine (10.4 ms, 4,691×)

FlashAttention on AMX. For each (head, 32-query block), walk 32-key blocks up to the diagonal:
**S = Q·Kᵀ** is a 2×2 grid of tile products (head dim 64 = two K-steps); the online softmax runs on S in FP32 with
AVX-512 and writes **P** in BF16; **P·V** goes back through AMX. The output O must be rescaled whenever a row's
running max changes, and tiles can't be scaled in place, so each block's P·V lands in fresh tiles and is added into
O (32×64 FP32, in L1) with AVX-512. The 1/√64 scale is folded into Q, which is exact in BF16 because it's a power of two.

**The first draft was barely faster (5.1 → 4.6 ms), and timing its parts showed why:** repacking Q, K and V into the
layouts AMX wants (K transposed into VNNI pairs over the head dim, V into VNNI pairs over keys) took **4.0 ms**, more
than the attention arithmetic itself. The fix is **fusion**: the QKV matmul's epilogue now writes Q, K and V
directly in those layouts (`EPI_QKV`), so the FP32 Q/K/V matrix never exists. That moved ~0.5 ms into the QKV
matmul (scattered 2-byte stores) and removed the 4 ms pass. Attention went 5.7 → 2.4 ms.

## Where it stands on the roofline

![CPU roofline](../results/roofline_cpu.png)

| op (v8, BF16) | FLOP/byte | GFLOP/s | % of attainable | bound |
|---|---:|---:|---:|---|
| fc1+gelu | 386 | 2,222 | 17% | compute |
| attn_out+res | 205 | 1,930 | 23% | memory |
| qkv | 369 | 1,866 | 15% | compute |
| fc2+res | 341 | 1,715 | 13% | compute |
| attention | 261 | 682 | 6% | memory |
| ln1 / ln2 | 2.0 | 33–34 | 40% | memory |

Two lessons from this picture:

1. **A faster compute engine moves the ridge.** In FP32 the ridge was 19 FLOP/byte and everything was compute-bound.
   With AMX it's 307, and attention and the output projection fall on the *memory* side. This is the same thing
   that happened on GPUs from Volta to Blackwell, and why FlashAttention-4 had to change its softmax: once the matrix
   units got 2× faster, the exp unit and memory became the limit.
2. **13% of the AMX roof is honest but low.** The FP32 path reached 50% of its roof after six careful steps. The
   AMX path is two steps old.

## What is left (do these yourself, this is the learning)

1. **AMX matmuls at 13–23% of roof.** Each `TDPBF16PS` needs one fresh 1 KB tile load (4 loads per 4 multiplies).
   Find out whether tile loads, not multiplies, are the limit: count cycles with `perf` and compare with the 16-cycle
   `TDPBF16PS` throughput. Then try software prefetch of the next K-step's tiles, a 128×128 task with A rows kept in
   L1, and compare against **oneDNN** (`torch.matmul` on BF16 tensors uses it): that's this machine's cuBLAS.
2. **Attention at 6%.** 32×32 blocks mean a full softmax round trip (tile store → AVX-512 → BF16 → tile load) per
   1,024 scores. Try 64-key blocks, and keep the running max per 32-row block lazily (rescale O only when the max
   grows by more than a threshold, which is one of FlashAttention-4's tricks).
3. **The K/V scatter in the QKV epilogue** writes 2-byte values one at a time. Interleave two rows with
   `vpermt2w` and write whole 64-byte lines.
4. **LayerNorm runs at 40% of DRAM bandwidth.** Fuse it into the A-operand path of the next matmul: the normalized
   row is only ever consumed there.
5. **FP32 path, 50%.** Find where the rest goes in v6's matmuls with `perf stat` / `perf annotate` on a non-VM machine:
   redundant A packing per column group, C tile reloads per K block, no prefetch of the next W micro-panel.
