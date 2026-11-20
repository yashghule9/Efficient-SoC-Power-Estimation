# Table I analog — Design(s) used

**Paper's Table I** evaluates three SoCs: RISC-V Shakti C-class (Freepdk45, I-Cache/D-Cache/Pipeline/Glue Logic, 1x relative size), RISC-V Rocket+Gemmini (Freepdk45, Frontend/D-Cache/Core/Gemmini/Glue Logic, ~4x), and ARM SSE-300+EthosU55 (GlobalFoundries 12lp+, AON/SYS/CPU, ~80x).

**Ours:** one design, not three. We never built or had access to Shakti, Rocket+Gemmini, or ARM SSE-300 — those require toolchains, IP, or RTL we don't have. This is the clearest scope gap versus the paper, stated plainly rather than padded with invented rows.

| Field | Paper (closest: Shakti C-class) | Ours |
|---|---|---|
| Design | RISC-V Shakti C-class | PicoRV32 (open-source RV32IM core) |
| Technology library | Freepdk45 | SkyWater sky130_fd_sc_hd (open PDK) |
| Blocks | I-Cache, D-Cache, Pipeline, Glue Logic (4) | `core`, `muldiv` (2) — a real structural split (PicoRV32 instantiates `pcpi_mul`/`pcpi_div` as separate sub-modules), not an artificial wrapper |
| Relative design size | 1x (smallest of the paper's three) | Smaller still — PicoRV32 is a minimal single-issue core with no cache hierarchy |
| RTL simulator | Synopsys VCS | Verilator / Icarus Verilog |
| Power tool | Synopsys Spyglass | Yosys synthesis + sky130 liberty cell data (SCOPE), deterministic synthetic model (PACE pilot, Milestone A) |

No fabricated rows for Rocket+Gemmini or ARM SSE-300 — we have no data for either.
