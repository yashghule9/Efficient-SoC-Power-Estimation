# Overall: how much of the paper is reproduced

One line per component, plainest-possible verdict first.

| Component | Reproduced? | Headline number | Real or flagged-as-not-real |
|---|---|---|---|
| SCOPE | Yes, algorithm faithful | `core` 3.38% MAPE vs. paper's 3.18% | Real — closest match in the project |
| SCOPE block ordering (Table V analog) | Yes | Reverse order: `muldiv` MAPE 5.57%→7.33% | Real, same direction as paper |
| PACE — `core` activity | Yes | 79.95% vs. 66.69% all-zero baseline | Real |
| PACE — `muldiv` activity | Measured, but invalid | 94.52% vs. 95.06% all-zero baseline | **Not real — below baseline** |
| PACE — length prediction | Measured, below target on both blocks | `core` 18.68%, `muldiv` 15.24%, paper 1.7% | Real number, large gap |
| Integration (PACE→SCOPE), `core` | Yes | 10.27% power MAPE, paper <7% | Real, large gap |
| Integration (PACE→SCOPE), `muldiv` | Yes, two PACE models combined | 7.94% power MAPE, paper <7% | Real — closer to paper than `core`, despite `muldiv`'s invalid activity number (power MAPE and activity accuracy diverge; see `comparison/integration_vs_paper.md`) |
| Integration speedup | Yes, `core` only | 96-118x (paper 270-350x) | Real, after fixing a batching bug that first showed 0.7-0.8x |
| RECALL algorithm | Yes, faithful | `muldiv`: 1.2% at K=8 vs. random's 8.3% | Real |
| RECALL — `core` | Run, inconclusive by construction | ~1-2% error at every K including random | Honestly flagged, not a result |
| Shakti C-class / Rocket+Gemmini / ARM SSE-300 | **No** | — | Paper's actual target hardware; never touched |
| RECALL's full per-cycle unified model | **No** | — | Scalar-per-config GP used instead, stated as a simplification |

**Bottom line for an interview:** every algorithmic piece of the paper (SCOPE, PACE, RECALL, and the PACE→SCOPE integration that ties them together) has a working, measured pilot implementation on real RTL and real data — not a mockup. None of them reach the paper's reported accuracy yet, the paper's real target hardware was never used, and one number (`muldiv` activity accuracy) that looked like a result turned out, on checking, not to be one. That last point is worth leading with if asked "what would you do differently" — it's evidence of having actually checked the numbers, not just reported them.
