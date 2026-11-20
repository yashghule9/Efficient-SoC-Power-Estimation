# PACE: paper vs. ours

| Metric | Paper (Sec. IV-C, Fig. 6a / Table VI) | Ours (held-out, best runs) | Gap |
|---|---|---|---|
| Sequence-length MAPE | 1.7% (aggregate, R²=0.982) | `core` 18.68%, `muldiv` 15.24% | ~9-11x worse |
| Activity accuracy | Mean 84.7% (range 78.2-89.3%) | `core` 79.95% (**real**, beats a 66.69% baseline by 13.3 points) | `core`: 4.75 points below paper mean, but a genuine result |
| Activity accuracy | — | `muldiv` 94.52% (**not real** — below its own 95.06% all-zero baseline) | Not a valid comparison; see `tables/table_VI_pace_accuracy.md` |

**Verdict:** `core`'s activity-prediction result is genuine and respectable — close to the paper's own Core-block row (78.21%) almost by coincidence, and a real 13-point improvement over the trivial baseline. Everything else is below target:

- **Length MAPE is the dominant, unresolved gap**, on both blocks. Root-caused (not just measured) across this project: the model systematically under-predicts long windows (over 80 cycles) even on *training* data it has seen, which rules out both memorization and pure distribution-shift explanations. A linear model on token counts does nearly as well as the network at predicting length (leave-one-out mean ~10-12% vs. our network's 15-19%), which says the limiting factor is how the sequence model uses the information, not whether the information exists in the trace.
- **`muldiv`'s activity number is a baseline-detection failure, not a result.** This is the single most important correction in this reproduction pass — see `tables/table_VI_pace_accuracy.md` for the full story and why it happened (sparse ground truth, ~4.8% positive rate, never checked against a trivial baseline until this pass).

**What's not reproduced:** the paper's actual training data scale (full RISC-V ISA test + benchmark suites, vs. our 14 hand-written microbenchmarks), and PACE on the paper's real target chips.

Chart: `figures/pace_paper_comparison.png` (pre-existing, copied in). New: `figures/fig6_analog_pace_core.png` (this pass) — length scatter, activity-error-vs-length, per-proxy error vs. SCOPE weight, and a ground-truth-vs-predicted activity heatmap, all from real held-out predictions.
