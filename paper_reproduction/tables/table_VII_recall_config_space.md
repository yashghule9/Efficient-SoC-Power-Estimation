# Table VII analog — Configuration parameters

**Paper's Table VII**: Rocket+Gemmini has 126 valid configurations (cache sets/ways/replacement policy, Gemmini PE array/scratchpad/accumulator sizing); Shakti C-class has 144 (register file style, cache sets/ways/replacement/ports).

**Ours** — PicoRV32 microarchitecture parameters (real Verilog `parameter`s on the core, not invented knobs), `rtl/sim/top.v`:

| Parameter | Values | What it changes |
|---|---|---|
| `BARREL_SHIFTER` | {0, 1} | single-cycle barrel shifter vs. serial shift-by-1 |
| `TWO_CYCLE_ALU` | {0, 1} | one-cycle vs. two-cycle ALU operations |
| `ENABLE_FAST_MUL` | {0, 1} | fast multiplier vs. iterative shift-add multiply — the one parameter that substantially restructures `muldiv` (807 vs. 1,223 signal bits between settings) |
| `ENABLE_REGS_DUALPORT` | {0, 1} | dual-port vs. single-port register-file read |
| **Total valid configurations** | **16** ($2^4$, all valid — no invalid combinations like the paper's Rocket+Gemmini space has) | |

Smaller than the paper's 126/144 by almost an order of magnitude — PicoRV32 has no cache hierarchy or accelerator to parameterize the way Rocket+Gemmini's Gemmini unit or either core's cache does. All 16 configurations were actually built and simulated (not interpolated), so the RECALL active-learning result is measured against real ground truth for the whole pool, the same way the paper's own evaluation needs a fully-labeled pool to measure error on unseen configurations.
