# Paper Reproduction: Every Table, Every Figure, Ours vs. the Paper's

Built from the paper (*Efficient SoC Power Estimation With Machine Learning*, Pandit, Dey,
Raghunathan, IEEE TVLSI 2026) and this repository's own real result files — no invented
numbers. Where we have no data for something the paper reports (its three real SoCs, DEEP,
APOLLO*), that's stated directly rather than filled in.

## Layout

```
tables/       one file per paper table (I-VII), paper's numbers next to ours
figures/      our own version of every reproducible paper figure, from real runs
comparison/   paper vs. ours, per component, with the gap stated plainly
```

## Start here

[`comparison/overall_summary.md`](comparison/overall_summary.md) — one table, every
component, real-or-flagged-as-not-real. The single most important line in it: `muldiv`'s
PACE activity accuracy (94.52%) looked like a result and wasn't — it's below the trivial
all-zero baseline (95.06%). Caught and corrected during this reproduction pass, not hidden.
See [`tables/table_VI_pace_accuracy.md`](tables/table_VI_pace_accuracy.md) for the full story.

## Tables

| File | Paper table | What it covers |
|---|---|---|
| [table_I_soc_summary.md](tables/table_I_soc_summary.md) | I | Design(s) evaluated — paper has 3, we have 1 (PicoRV32) |
| [table_II_benchmark_sets.md](tables/table_II_benchmark_sets.md) | II | Train/test benchmark sets |
| [table_III_hyperparameters.md](tables/table_III_hyperparameters.md) | III | PACE/SCOPE/RECALL hyperparameters |
| [table_IV_proxy_counts.md](tables/table_IV_proxy_counts.md) | IV | SCOPE proxy counts per block |
| [table_V_block_ordering.md](tables/table_V_block_ordering.md) | V | Block-ordering ablation — ran it ourselves, real result |
| [table_VI_pace_accuracy.md](tables/table_VI_pace_accuracy.md) | VI | PACE activity accuracy — **contains the baseline correction** |
| [table_VII_recall_config_space.md](tables/table_VII_recall_config_space.md) | VII | RECALL configuration-parameter space |

## Figures

| File | Paper figure | Built from |
|---|---|---|
| `paper_comparison.png` | — | SCOPE vs. paper (pre-existing, copied in) |
| `pace_paper_comparison.png` | — | PACE vs. paper (pre-existing, copied in) |
| `fig6_analog_pace_core.png` | Fig. 6 | **New this pass** — length scatter, activity error vs. length, per-proxy error vs. SCOPE weight, ground-truth-vs-predicted activity heatmap. All from real held-out predictions (`scripts/plot_pace_fig6_analog.py`). |
| `fig7_analog_speedup.png` | Fig. 7 | **New this pass** — real measured wall-clock speedup (`scripts/measure_speedup_rtl.py` + `scripts/measure_speedup.py`), including the 0.7-0.8x unbatched measurement bug we found and fixed |
| `recall_results_muldiv.png` | Fig. 8 / 9 | RECALL vs. random, and the diversity/uncertainty ablation (pre-existing, copied in) |
| `recall_paper_comparison.png` | — | RECALL vs. paper, same bar-chart style as SCOPE/PACE comparisons (new this pass) |

## Comparison

| File | Component |
|---|---|
| [scope_vs_paper.md](comparison/scope_vs_paper.md) | SCOPE — closest result to the paper in this project |
| [pace_vs_paper.md](comparison/pace_vs_paper.md) | PACE — `core` real, `muldiv` activity number corrected |
| [recall_vs_paper.md](comparison/recall_vs_paper.md) | RECALL — mechanism reproduced, `muldiv` real, `core` inconclusive by construction |
| [integration_vs_paper.md](comparison/integration_vs_paper.md) | PACE→SCOPE end to end — the paper's actual headline claim, measured for the first time in this project |
| [overall_summary.md](comparison/overall_summary.md) | Everything, one table |

## How these were produced (so they're regenerable, not static)

```bash
# Table V (block-ordering ablation) -- run in WSL (needs skglm)
python3 scripts/run_scope.py --benchmarks arith branchy memstride callheavy smoke divheavy \
    --test-benchmarks bitops muldiv_mix --labels-root data/labels_liberty \
    --order-override muldiv core --out-suffix _reverse_order

# Figure 6 analog (PACE qualitative results)
python3 scripts/plot_pace_fig6_analog.py --block core --run-dir data/pace_results/core_std \
    --scope-model data/scope_results/model_labels_liberty_core.npz --stop-prior-gamma 2

# Figure 7 analog (measured speedup) -- RTL side in WSL, PACE side on Windows/CUDA
python3 scripts/measure_speedup_rtl.py --bench bitops --block core \
    --scope-model data/scope_results/model_labels_liberty_core.npz        # (WSL)
python3 scripts/measure_speedup.py --bench bitops --block core \
    --run-dir data/pace_results/core_std --stop-prior-gamma 2             # (Windows)
python3 scripts/plot_speedup.py --benches bitops muldiv_mix

# The all-zero baseline check (table_VI's correction) -- see that table's
# source note; a short inline script against data/pace/{core,muldiv}_test.
```
