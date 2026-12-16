# Making GPT-2 2× faster than torch.compile on a free GPU

*A plain-language account of [transformer-ladder](README.md). All numbers come from free Google Colab Tesla T4s, and
every run log is in [`results/`](results/).*

## The goal

Take one piece of a language model, a GPT-2 transformer layer, and make it fast by hand at every level: plain C on a
CPU, CUDA on a GPU, Triton, and several processes training together. Then use those kernels to run the real GPT-2
and compare against the tools people actually use.

The rule from the start: **no number counts unless it is checked against a reference answer and compared with what
the hardware can physically do** (its "roofline": the peak maths speed and the peak memory speed, both measured).

## The result

GPT-2 small (124 million parameters, OpenAI's trained weights), generating text one token at a time on a T4:

| | Tokens per second |
|---|---|
| Hugging Face, FP16 | 105 |
| Hugging Face, FP16, static cache + `torch.compile` (CUDA graphs) | 323 |
| **This engine, FP16 weights** | **657**, same 200 tokens as Hugging Face FP32 |
| **This engine, INT8 weights** | **1,045**, perplexity 1.6% higher |

## Why it is faster

When a model writes one token at a time, the GPU does very little maths but has to read every weight, 247 MB per
token, from memory. So the speed limit is memory bandwidth, not compute. On the T4 that limit is 232 GB/s, which
means at most about 940 tokens per second in FP16.

Three things get close to it:

1. **Kernels shaped for one row.** A general matrix-multiply library is built for big matrices. With one token there
   is one row, and most of the GPU sits idle. Our kernels split the long side of each weight matrix across hundreds of
   small blocks (split-K) so all 40 of the T4's processors are reading weights at once.
2. **Doing several steps in one pass.** LayerNorm, adding the bias, GELU, the residual and writing the new key and
   value into the cache all happen inside the matrix kernel, in the block that finishes last. Fewer passes over
   memory, and 5 kernels per layer instead of 13.
3. **One CUDA graph per token.** All 63 kernels of a token are recorded once and replayed. The token and its position
   live in GPU memory, so the CPU never waits for the GPU between tokens.

Hugging Face's compiled version also uses CUDA graphs, so the remaining 2× is the kernels: ours read weights at
162 GB/s, theirs at 80 GB/s (same session).

**INT8** stores each weight in one byte instead of two, with one scale per column. Half the bytes gave 1.6× the
speed, not 2×. Comparing the two runs shows why: the weights now stream at about 94% of the memory limit, and what
is left is a fixed cost of about 0.39 ms per token in the 63 small kernels. That is the next thing to fix.

## Four numbers that were wrong

The most useful lesson was how often a benchmark lies without crashing:

1. **A tensor-core speed of 109 TFLOP/s on a GPU rated for 65.** The test only read part of its result, so the
   compiler most likely skipped half the work. Fixed: 62.0.
2. **A clock speed of 209 MHz.** The clock was read inside the kernel, where the compiler can move it. Reading it
   from `nvidia-smi` showed the real answer: the T4 hit its 70 W power limit and ran at 1380 MHz.
3. **Triton 20× slower than cuBLAS.** Not a bug in our code: on this older GPU, Triton does not use the tensor cores
   at all. Counting the instructions it generates for two GPU generations proved it.
4. **A memory speed of 283 GB/s on memory rated for 232.** The test was small enough to fit in the GPU's cache, so it
   measured the cache.

Each was caught because the number was impossible. Each wrong run is kept in the repository, next to the fix.

## How quality was checked

- Every CUDA version is compared op by op with a CPU reference; a mismatch prints `WRONG` next to the op.
- GPT-2's first prediction matches Hugging Face FP32 to 0.05% (FP16) and 1.3% (INT8), with the same top-5 tokens.
- **Teacher forcing** measures INT8 fairly: given Hugging Face's own 200 tokens one at a time, INT8 picks the same
  next token 95.5% of the time, and the perplexity of that text rises 1.6%.

## What I would do next

- Fewer, larger kernels per layer, to cut the 0.39 ms fixed cost per token.
- Run on an A100 (free credits exist, for example on Modal) for real Triton numbers and a two-GPU all-reduce test.
- Sampling (temperature, top-k) instead of always taking the most likely token, so GPT-2 small stops repeating itself.

## How it was built

With Claude Code as an AI pair programmer, step by step: write a version, run it on Colab, read the numbers, decide
what to change. The decisions, the runs and every wrong number are in the commit history and the logs.
