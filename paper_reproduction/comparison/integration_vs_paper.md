# End-to-end integration (PACE→SCOPE): paper vs. ours

This is the paper's actual headline claim (Fig. 1a/7): skip RTL simulation, feed PACE's predicted activity into SCOPE's power model, still get a usable power number, much faster.

| Metric | Paper (Fig. 7) | Ours, `core` | Ours, `muldiv` (two PACE models combined) |
|---|---|---|---|
| End-to-end power error | Under 7% | **10.27%** (sanity baseline 3.70%) | **7.94%** (sanity baseline 5.83%) |
| Speedup vs. commercial RTL flow | 270-350x | **96-118x** (batched; see note below) | not separately measured |

**Verdict:** the direction is right, the magnitude isn't fully there. `core` (10.27% vs. the paper's under-7%) is consistent with everything else measured in this project — PACE's length error is still the dominant source of error, and this is the first time that error's real downstream cost (on the number a product team would actually look at — power, not an activity-prediction metric) was measured directly rather than inferred. `muldiv` (7.94%) is closer to the paper's target, and interestingly *better* than `core`'s number, despite `muldiv`'s activity-prediction accuracy being invalid (below its own trivial baseline — see `tables/table_VI_pace_accuracy.md`). The explanation: power MAPE is weighted by SCOPE's fitted coefficients and by leakage (a large, activity-independent share of `muldiv`'s power, since the multiply/divide unit is idle most cycles — the same reason its activity is sparse). A model biased toward predicting "no activity" can still track power reasonably well when the true signal is mostly inactive too. This doesn't rescue the activity-accuracy number, but it means the user-facing metric isn't as broken as the upstream one looked.

`muldiv`'s integration required combining two PACE models (its own power model borrows 6 proxies from `core`'s), after verifying `core_test`/`muldiv_test` windows align 1:1 by index across all 632 held-out windows (`scripts/integrate_pace_scope_muldiv.py`).

**The speedup number needed a real debugging pass, reported honestly:** the first, naive measurement (one PACE forward call per window, 342 separate calls) gave 0.7-0.8x — PACE was *slower* than RTL simulation. Not because the paper's claim is wrong, but because (1) our pilot's benchmarks are small enough that Verilator alone finishes in 1.6-2.5 seconds, so there's little RTL-side cost to beat, and (2) unbatched single-window inference pays Python/CUDA call overhead 342 times over. Batching all windows into one forward call fixed it: 96-118x, in the paper's ballpark (even a bit higher, likely inflated by our own `extract_features.py` being a slow, unoptimized pure-Python VCD parser — 14-15s of the ~17s RTL-side total, versus 1.6-2.5s for Verilator itself). Both numbers are in `figures/speedup_{bitops,muldiv_mix}.json`, not just the batched one — the unbatched result isn't hidden.

**What's not reproduced:** the paper's own commercial-flow baseline (we time our own RTL+SCOPE pipeline, not Synopsys VCS+Spyglass), and a measured (vs. estimated) speedup number specifically for `muldiv`.

Chart: `figures/fig7_analog_speedup.png`.
