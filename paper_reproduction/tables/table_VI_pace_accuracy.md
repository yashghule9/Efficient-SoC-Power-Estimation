# Table VI analog — PACE accuracy per block

**Paper's Table VI**: activity prediction accuracy per block, 9 rows across Rocket+Gemmini (Frontend 86.61%, Core 78.21%, D-Cache 84.21%, Glue Logic 83.77%, Gemmini 89.31%) and Shakti C-class (I-Cache 85.82%, Pipeline 81.66%, D-Cache 84.29%, Glue Logic 88.77%). Mean ≈ 84.7%.

**Ours** (PicoRV32, held-out test = `bitops`+`muldiv_mix`, best runs per block — `core_std`: standardized token-count head; `muldiv_tok`: token-count head, not standardized; both trained on the same 10-program set, source: `data/pace_results/{core_std,muldiv_tok}/results.json`), **with the trivial all-zero baseline computed and checked, not assumed**:

| Block | Activity accuracy | All-zero baseline | Real gain over baseline | Sequence-length MAPE |
|---|---|---|---|---|
| `core` | 79.95% | 66.69% | **+13.3 points — real** | 18.68% |
| `muldiv` | 94.52% | **95.06%** | **−0.5 points — WORSE than baseline** | 15.24% |

**This is a correction, not a footnote.** Earlier in this project's own discussion, `muldiv`'s 94.5% was compared against the paper's 84.7% mean and treated as "crossing" the paper's accuracy. Once checked against the trivial baseline (predict every proxy inactive, every cycle — computed directly from the held-out window labels, `data/pace/muldiv_test`), `muldiv`'s proxies are active only about 4.8% of the time, so a model that never fires at all scores 95.06% — higher than ours. **The `muldiv` activity number is not evidence that PACE learned anything there.** `core`'s number survives the same check (66.69% baseline vs. 79.95% achieved) and is the one real activity-prediction result in this pilot.

Why `muldiv` might be this sparse/hard: its selected proxies (internal multiplier/divider registers, e.g. `pcpi_mul.rs1[0]`, `mul_counter[0]`) only toggle while a MUL/DIV instruction is actually executing, which is a small fraction of any program's cycles — unlike `core`'s proxies (`mem_xfer`, `launch_next_insn`, etc.), which are active on a large, steady fraction of cycles regardless of instruction mix. This is flagged as open work, not solved: a loss term that penalizes trivial all-zero predictions specifically (e.g. a stronger `stop_pos_weight`-style fix, but for the activity channels, not just STOP) is the most direct next step.
