# Table IV analog — Power proxy counts

**Paper's Table IV** gives proxy counts per block for SCOPE vs. DEEP vs. APOLLO* (their re-implementation of APOLLO, not open-source). We don't have DEEP or APOLLO* implementations — only SCOPE is reproduced here, so this table has one method, not three.

**Ours** (PicoRV32, sky130-grounded labels, `data/scope_results/pilot_run_labels_liberty.json`):

| Block | Own proxies | Reused from other blocks | Proxies used in this block's regression | Held-out MAPE |
|---|---|---|---|---|
| `core` | 9 | 0 | 9 | 3.38% |
| `muldiv` | 7 | 6 (from `core`) | 13 | 5.57% |
| **Total (paper's Table IV convention: sum per block)** | | | **22** | |
| **Distinct underlying signals (deduplicated across blocks)** | | | **15** (muldiv's 6 reused are a subset of core's 9) | |

Both totals are reported because the paper's own Table IV "Total" row isn't explicit about which convention it uses; the sum-per-block number (22) is directly comparable to how their row totals are computed (reused proxies counted once per block that uses them), the deduplicated number (15) is the more literal "how many distinct wires does the whole design need to monitor."

The paper's own number for comparison (Table V, Shakti C-class, SCOPE ordering): 123 proxies, 3.18% MAPE — a much larger design (4 blocks, real multi-cycle cache/pipeline logic), not apples-to-apples; see `comparison/scope_vs_paper.md`.
