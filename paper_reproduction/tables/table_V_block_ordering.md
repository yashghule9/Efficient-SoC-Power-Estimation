# Table V analog — Impact of block ordering

**Paper's Table V** (Shakti C-class, 4 blocks): SCOPE ordering = 123 proxies, 3.18% MAPE. Reverse SCOPE = 167 proxies, 4.66% MAPE. Random = 151±14 proxies, 3.91±0.46% MAPE (mean/std over 5 seeds).

**Ours** (PicoRV32, `core`+`muldiv`, sky130 labels). With only 2 blocks there are exactly 2 possible orderings total, so unlike the paper's 4-block case, "Random" here isn't a distinct third condition — it's a coin flip between the two rows already shown, not a separate number. Stated plainly rather than inventing a third row. Produced via `scripts/run_scope.py --order-override`:

| Block ordering | Proxies (paper's sum convention) | `muldiv` held-out MAPE | `muldiv` held-out R² | `core` held-out MAPE |
|---|---|---|---|---|
| **SCOPE (correlation-chosen): core → muldiv** | 22 | 5.57% | 0.285 | 3.38% |
| **Reverse: muldiv → core** | 18 (fewer *slots*, but 17 *distinct* signals, more than SCOPE order's 15 — muldiv loses the ability to reuse `core`'s proxies, so it needs 9 of its own instead of borrowing 6) | 7.33% | 0.119 | 3.58% |

Same qualitative direction as the paper: reversing the order makes the block that would otherwise reuse proxies (`muldiv` here, the smaller-correlation block) noticeably worse — MAPE up 32% relative (5.57%→7.33%), R² roughly halved (0.285→0.119). `core`'s own accuracy barely moves (3.38%→3.58%) because it had 0 reused proxies either way — it was always "first" in terms of information it could draw on. The paper's own gap is smaller in relative terms (3.18%→4.66%, about +47%) but the direction and magnitude are consistent with the mechanism SCOPE claims: training correlated blocks first, so later blocks can borrow their proxies, measurably helps.

Raw output: `data/scope_results/pilot_run_labels_liberty.json` (SCOPE order) vs. `data/scope_results/pilot_run_labels_liberty_reverse_order.json` (reverse).
