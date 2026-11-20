# Table II analog — Training and test benchmark sets

**Paper's Table II:** for RISC-V SoCs, train = {datapath stress tests, NPU testbenches, SoC min/max power tests}, test = {RISC-V ISA tests, RISC-V benchmarks (Vvadd, Median), Baremetal gemmini-rocc-tests}. Train and test sets are disjoint, hand-picked to exercise different behavior.

**Ours** (PicoRV32, `core`/`muldiv`), real benchmark names from this repo:

| Set | Benchmarks | Count | Purpose |
|---|---|---|---|
| SCOPE train | `arith`, `branchy`, `memstride`, `callheavy`, `smoke`, `divheavy` | 6 | Proxy selection + power-model fit |
| SCOPE/PACE held-out test | `bitops`, `muldiv_mix` | 2 | Never used in SCOPE or PACE training; `muldiv_mix` chosen specifically because it's genuinely multiply/divide-heavy, so held-out `muldiv` accuracy means something (see README "Findings") |
| PACE train (added later) | + `byteops`, `sort`, `vecdot`, `matrix`, `calltree`, `fnptr`, `ackermann`, `hanoi` | +8 (14 total) | Closes real gaps in the original 6: byte/halfword access, data-dependent branching, and — the biggest single fix — call-heavy control flow (recursion, indirect calls), added after the leave-one-out evaluation showed `callheavy`-style programs were the worst-generalizing case |

Same principle as the paper (train/test disjoint, chosen to exercise different behavior), scaled down to what a single small pilot core needs: 14 hand-written microbenchmarks instead of full ISA-test and NPU suites, because PicoRV32 doesn't implement the privileged ISA those suites assume (see README "Findings" — vanilla riscv-tests traps ~162 cycles in).
