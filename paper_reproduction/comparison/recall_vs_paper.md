# RECALL: paper vs. ours

The paper doesn't publish a single scalar RECALL "accuracy" number comparable across design spaces — its result is a curve (error vs. K, Fig. 8) and an ablation (Fig. 9), both specific to its own 126/144-configuration spaces. So this comparison is about whether the *mechanism* works, not a number-vs-number table.

| Aspect | Paper (Fig. 8/9, Rocket+Gemmini & Shakti C-class) | Ours (PicoRV32, 16 configs) |
|---|---|---|
| Config space size | 126 / 144 | 16 |
| Labels needed for <10% error | 14 (Rocket+Gemmini, Sec. IV-E text), 10 (Shakti C-class) | 7 (`muldiv`, first K where RECALL's MAPE < 10%) |
| RECALL vs. random | RECALL converges faster, lower variance | Same: RECALL reaches <1% error 2 labels before random does (K=8 vs K=10) |
| Unified model | Per-cycle features merged across configs | Scalar GP per config (stated simplification, not hidden — see `docs/project_guide.tex`'s RECALL section) |
| Diversity vs. uncertainty ablation | Not stated in detail here | Diversity dominates in our 16-point binary hypercube (tracks full RECALL almost exactly); uncertainty-only is competitive and sometimes better early (K=4-6) — a genuinely different ablation result from what the paper's framing would suggest, attributed to the small, low-dimensional, discrete space |

**Verdict:** the active-learning *mechanism* reproduces the paper's qualitative claim on `muldiv`, where the chosen parameters actually move power (70% range). `core` is inconclusive by construction — its four parameters barely touch its power (7.6% range), so every strategy including random looks good trivially; this was identified and stated as a pilot limitation, not glossed over.

**What's not reproduced:** the paper's real per-cycle unified model, and a config space at the paper's scale.

**On the label-efficiency number:** 7 labels needed vs. the paper's 10-14 is not a win — our
config space (16) is an order of magnitude smaller than the paper's (126-144), so needing
fewer absolute labels is expected regardless of selection-strategy quality. Stated directly
in the chart rather than implied as an improvement.

Charts: `figures/recall_results_muldiv.png` (error-vs-K curve + ablation, pre-existing,
copied in); `figures/recall_paper_comparison.png` (new this pass — direct paper-numbers bar
comparison, same style as the SCOPE/PACE comparison charts).
