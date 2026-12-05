# Layer 5: chip design

**Learn:** Verilog, systolic arrays (how TPUs do matmul).
**Build:** a tiny matrix-multiply accelerator in Verilog, simulated, then on real silicon via Tiny Tapeout.

> **Gate: don't start this until Layers 1–3 are done** (GPU results committed for L1 and L3). This layer makes you
> rare, but only if the core path is already solid.

## Plan

1. **Read** Jouppi et al., *In-Datacenter Performance Analysis of a Tensor Processing Unit* (ISCA 2017). Note
   the 256 × 256 weight-stationary systolic array and why the paper's own roofline shows most production workloads
   were memory-bound on TPUv1.
2. **A 4 × 4 weight-stationary systolic array** in Verilog: each processing element holds one weight, multiplies the
   activation flowing in from the left, adds the partial sum flowing down, and passes both on. Start with int8
   inputs and int32 accumulators (no floating point in hardware yet).
3. **Simulate and verify** with Icarus Verilog or Verilator + cocotb. Feed it real slices of the layer's weights
   (quantized to int8 from the golden file) and check the outputs against NumPy, bit-exact.
4. **Fit the Tiny Tapeout budget.** One tile is roughly 1,000 standard cells with 8 in / 8 out / 8 bidirectional
   pins, so the array must stream data through narrow ports. Expect a 2 × 2 or 4 × 4 array of int4/int8 PEs.
   Doing that I/O and area trade-off is the real design work.
5. **Tape out** on the next Tiny Tapeout shuttle and, when the chip comes back, run the same test vectors on silicon.

**Tie-in with Alien Silicon:** its `aliensilicon/chips/` package describes chips by their units and bandwidths. Write a
chip profile for your systolic array and check that the cost model predicts its cycle count from the simulation.

## Resources

- Tiny Tapeout (tinytapeout.com): docs, templates, shuttle dates.
- Jouppi et al., TPU paper (ISCA 2017). H. T. Kung, *Why Systolic Architectures?* (IEEE Computer 1982).
- *Digital Design and Computer Architecture* (Harris & Harris), for Verilog itself.
