# SCOPE: paper vs. ours

| Metric | Paper (Shakti C-class, Table V, SCOPE ordering) | Ours (PicoRV32, sky130 labels) | Gap |
|---|---|---|---|
| Held-out power MAPE | 3.18% | `core` 3.38%, `muldiv` 5.57% | `core` within 0.2 points; `muldiv` +2.4 points |
| Proxies | 123 (4 blocks) | 22 sum / 15 distinct (2 blocks) | Not comparable in absolute terms — far smaller design |
| Toolchain | Synopsys VCS + Spyglass, Freepdk45 | Verilator + Yosys/sky130 (open) | Different everywhere |

**Verdict:** the closest thing to a real win in this whole project. `core`'s held-out MAPE (3.38%) lands within 0.2 points of the paper's own number on a completely different chip, node, and toolchain. `muldiv` is worse (5.57% vs. 3.18%) — expected, since it has the lower held-out R² (0.285) of the two blocks, meaning the linear power model itself explains less of `muldiv`'s power variance, independent of anything PACE does downstream.

**What's not reproduced:** the paper's actual target (Shakti C-class) at the paper's actual scale (123 proxies across 4 blocks with real cache/pipeline structure). Everything here is a PicoRV32 pilot — informative about whether the *algorithm* works, not whether it scales to the paper's real design.

Chart: `figures/paper_comparison.png` (pre-existing chart, copied in here).
