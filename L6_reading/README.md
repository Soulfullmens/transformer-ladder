# Layer 6: stay current

**One deep-dive every week.** Write 3–5 lines per entry. A log you actually keep beats a long list you don't.

Sources: NVIDIA architecture whitepapers (Volta → Blackwell), Chips and Cheese (microarchitecture deep-dives),
SemiAnalysis (industry and systems), plus papers when a deep-dive cites one.

## Format

```
### YYYY-MM-DD: <title> (<source>, <link>)
- Claim: the one number or design choice that matters.
- Why: what constraint it comes from (power, area, bandwidth, yield, cost).
- Ladder link: which layer it touches, and what you would measure to check it.
```

## Suggested first eight (in order)

1. NVIDIA Turing whitepaper: the T4 you are actually running on (SM layout, tensor cores, GDDR6).
2. NVIDIA Ampere (A100) whitepaper: async copy, TF32, structured sparsity.
3. NVIDIA Hopper (H100) whitepaper: TMA, warp-group MMA, thread-block clusters, FP8.
4. NVIDIA Blackwell whitepaper: TMEM, FP4, and why FlashAttention-4 changed its softmax (see the time-machine result
   in the Alien Silicon README).
5. Chips and Cheese: any deep-dive on the CPU core in your laptop. Compare its numbers with your
   `make cpu-peak` results.
6. Chips and Cheese: an AMD CDNA (MI300) deep-dive: a non-NVIDIA memory hierarchy.
7. SemiAnalysis: a piece on NVLink / scale-up networking (Layer 3 context).
8. Google TPU v4 paper (Jouppi et al., ISCA 2023): optical circuit switches and 3D torus (Layer 3 + 5 context).

## Log

<!-- newest first -->
