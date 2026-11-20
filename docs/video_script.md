# Video Presentation Script — Efficient SoC Power Estimation (ML-Power Reproduction)

Target length: ~13-14 minutes. Written to be read aloud almost verbatim, with an
"ON SCREEN" cue before each narration block telling you exactly what to have open.
Record screen + voice together (OBS / Windows Game Bar / Zoom local recording all
work); you don't need to edit narration and screen separately.

Open these before you start recording, in separate tabs/windows, so you can
alt-tab instead of searching mid-take:
1. This repo in VS Code / Explorer, root folder open.
2. `docs/evaluation_report.pdf` (the file you just rebuilt — has every figure below).
3. A terminal at the repo root.
4. `docs/scope_scorecard.html` open in a browser.
5. The original paper PDF (`Efficient_SoC_Power_Estimation_With_Machine_Learning.pdf`), for the one moment you show the title page.

---

## Scene 1 — Title & Hook (0:00–0:30)

**ON SCREEN:** Paper's title page (page 1 of the PDF), then cut to the repo's
GitHub/folder view.

**SAY:**
"This is a reproduction of 'Efficient SoC Power Estimation With Machine
Learning' — Pandit, Dey, and Raghunathan, IEEE Transactions on VLSI Systems,
April 2026. The paper proposes ML-Power: a framework that replaces slow RTL
power simulation with three learned components. My goal was to reproduce all
three on an open-source RISC-V core, using only free tools, and to measure
every claim directly instead of taking the paper's numbers on faith."

---

## Scene 2 — The Problem (0:30–1:30)

**ON SCREEN:** `docs/evaluation_report.pdf`, page with "Problem Statement"
(Section 2) — or just talk over the title slide.

**SAY:**
"Chip designers need power estimates throughout the design cycle. The
accurate way is to simulate the RTL, record every signal's switching
activity, then run that activity through a commercial power tool on the
synthesized netlist. That's accurate but slow — it scales with design size
and workload length, and a configurable chip needs this redone for every
parameter combination.

ML-Power attacks this with three pieces: SCOPE picks a small set of 'power
proxy' signals and trains a linear power model per block. PACE replaces the
RTL simulation step itself — a sequence model predicts those proxies'
activity directly from an instruction trace, no RTL needed. And RECALL uses
active learning so a configurable IP block doesn't need a fresh model for
every configuration."

---

## Scene 3 — The Paper's Architecture (1:30–3:15)

**ON SCREEN:** `docs/evaluation_report.pdf`, Section 4 ("System Architecture"
→ "The Paper's Own Architecture Diagrams"). Show each figure full-screen for
10-15 seconds while you narrate it:
- Fig. 1 (page ~6): the (a) traditional-flow-vs-ML-Power diagram, (b) the
  ~300x speedup bar chart, (c) the training flow with RECALL.
- Fig. 2 (page ~7): the SCOPE methodology diagram (blocks, RTL sim, power
  analysis tool, block-wise models).
- Fig. 3 (page ~7): the PACE LSTM encoder-decoder diagram.
- Fig. 4 (page ~8): the RECALL active-learning acquisition diagram.

**SAY:**
"Here's the paper's own architecture. [Fig 1] On the left, the traditional
flow: RTL simulation, then RTL power model evaluation on every signal — slow.
On the right, ML-Power's flow: a transaction-level model feeds PACE, PACE's
predicted proxy activity feeds SCOPE's model, and you get per-cycle power
without ever running RTL simulation at inference time. The paper claims about
300x speedup from this.

[Fig 2] This is SCOPE specifically: RTL simulation on microbenchmarks
produces per-cycle traces, feature extraction turns that into a per-block
bit-transition matrix, and a correlation-ordered regression selects the
proxies and trains one power model per block.

[Fig 3] This is PACE: a tokenized instruction window goes into an LSTM
encoder, which produces a context vector; an LSTM decoder reads that context
and emits one row of predicted proxy activity per clock cycle until it
predicts a STOP bit.

[Fig 4] And RECALL: for a configurable design, it picks the next
configuration to actually simulate by combining how different it is from
what's already labeled — diversity — with how uncertain a Gaussian Process
surrogate is about it — uncertainty."

---

## Scene 4 — Our Reproduction Approach (3:15–4:15)

**ON SCREEN:** `README.md`, top section (lines 1–36), then the `Layout` code
block (lines 40–80).

**SAY:**
"The paper's own toolchain — Synopsys VCS, Spyglass, FreePDK45 — is
commercial and license-gated. I reproduced the same framework with free
tools instead: Verilator and Icarus for RTL simulation, Yosys plus the open
SkyWater sky130 PDK for synthesis and real gate-level power data, Spike for
the instruction-level trace PACE needs, and skglm for the MCP-regularized
regression SCOPE specifies.

The design under test is PicoRV32, a small open RISC-V core, split into two
real blocks — not an artificial split — because PicoRV32 actually
instantiates its multiply/divide logic as separate sub-modules: `core` and
`muldiv`. I confirmed that split in the VCD hierarchy and in the synthesized
netlist before relying on it."

---

## Scene 5 — Repo Tour: Code (4:15–6:15)

**ON SCREEN:** File explorer walking down the tree, then open these files and
actually scroll to the cited lines — don't just flash the file names:

1. `config/blocks.json` (all 23 lines — it's short, show the whole thing).
2. `scripts/run_scope.py`, lines 125–201 (the Algorithm 1 loop itself).
3. `scripts/pace_model.py` — scroll past the `PACEModel` class definition
   (encoder/decoder LSTM layers) so viewers see it's a real `nn.Module`, not
   a stub.

**SAY:**
"Let's actually look at the code, not just the file names.

[`config/blocks.json`] This is the block partition, and it matters that
it's real: `core`'s scope is `top.cpu`, excluding two sub-modules; `muldiv`'s
scope is exactly those two excluded sub-modules —
`picorv32_pcpi_mul` and `picorv32_pcpi_div`. PicoRV32 genuinely instantiates
these as separate sub-modules behind generate blocks. This isn't a config
file I invented to make the demo work — it's naming real RTL hierarchy paths.

[`scripts/run_scope.py`, line 125 on] This is the paper's Algorithm 1,
line by line: compute the block-level power correlation matrix, sort blocks
by decreasing total correlation — that's `np.argsort(-corr_sum)` right here
— then for each block in that order, append any already-selected proxies
from earlier blocks as extra features before fitting the MCP regression, and
record which selected proxies are genuinely new versus reused from another
block. That reuse bookkeeping is exactly what lets `muldiv` borrow `core`'s
proxies later.

[`scripts/pace_model.py`] And this is PACE's actual model — an embedding
layer, then `L` LSTM layers for the encoder, a context vector, and a decoder
LSTM that runs autoregressively. It's a plain PyTorch module, trained with
real backprop on real traces, not a mocked-up result."

---

## Scene 6 — Repo Tour: Data (6:15–7:45)

**ON SCREEN:** Terminal. Run (or show a pre-recorded clip of) each of these,
pausing on the output for a few seconds before moving to the next:

```bash
# 1. the pipeline actually running
scripts/run_benchmark.sh benchmarks/train/muldiv_mix 500000
python3 scripts/run_scope.py --benchmarks arith branchy memstride callheavy smoke divheavy \
    --test-benchmarks bitops muldiv_mix --labels-root data/labels_liberty

# 2. the real selected proxies, straight from the result file
python3 -c "
import json
d = json.load(open('data/scope_results/pilot_run_labels_liberty.json'))
print('training order:', d['training_order'])
for block, r in d['results'].items():
    print(block, 'own:', r['own_proxies'][:3], '... reused:', r['reused_proxies'][:3])
"

# 3. a PACE training run's result record
cat data/pace_results/core/results.json
```
If a live run is too slow/flaky for recording, show the terminal scrollback
from a prior run instead — don't risk a live failure on camera.

**SAY:**
"Here's the pipeline actually running: Verilator simulates a microbenchmark
on PicoRV32, dumps a VCD trace, and `run_scope.py` runs that Algorithm 1 loop
from a moment ago on the real data.

And here's the output, not just the headline number — the actual selected
proxies. `core` picks signals like `dbg_mem_valid` and `mem_xfer`, real
PicoRV32 register names. `muldiv` picks its own signals — things like
`pcpi_mul.rs1[0]` — but its `reused_proxies` list shows it also pulled in
three of `core`'s signals, including `dbg_mem_valid` again. That's SCOPE's
cross-block proxy sharing actually happening, visible in the result file, not
just claimed in a table.

And this is one PACE training run's full result record for the `core` block:
3,675 training windows, 648 validation, 632 held-out test, and the metrics
this report's `core` numbers come from — `test_length_mape` 27.0%,
`test_activity_accuracy` 80.1%. Every number in the report traces back to a
file that looks like this."

---

## Scene 7 — SCOPE Results (7:45–8:30)

**ON SCREEN:** `docs/evaluation_report.pdf`, Section 5 ("SCOPE Results") —
the results table, `scope_results.png`, and the paper's Fig. 5 comparison
image right below it. Or open `docs/scope_scorecard.html` in the browser for
the interactive version.

**SAY:**
"SCOPE's held-out results, using real sky130 cell power data, not synthetic
labels: `core` gets 3.38% MAPE, almost exactly matching the paper's 3.18% on
their much larger Shakti C-class design. `muldiv` is weaker, at 5.57%,
because its power signal is noisier. I also reran the paper's block-ordering
ablation directly — training `muldiv` before `core` so it can't reuse
proxies — and it gets measurably worse, same direction as the paper's own
ablation."

---

## Scene 8 — PACE Results, and the Honest Finding (8:30–10:00)

**ON SCREEN:** Section 6 ("PACE Results") — the headline table, then
`fig6_analog_pace_core.png` next to the paper's own Fig. 6 image right below
it, then `pace_paper_comparison.png`.

**SAY:**
"PACE is where the most important finding in this whole project shows up.
Activity accuracy counts correctly predicted bits. On `muldiv`, the selected
proxies — internal multiplier and divider registers — only toggle about 4.8%
of the time. A model that always predicts 'no activity' scores 95.06% on
this exact held-out set — higher than my trained model's 94.52%. That number
is not evidence PACE learned anything on `muldiv`. I only caught this by
explicitly checking against that trivial baseline, and I'm reporting it
because hiding a number like that would be worse than the number itself.

`core`'s number survives the same check — 66.69% baseline versus 79.95%
achieved, a real 13-point improvement — and lands almost exactly on the
paper's own Rocket+Gemmini 'Core' row of 78.21%. Sequence-length prediction
is the real open gap: 15–19% MAPE here versus the paper's 1.7%. I diagnosed
why — error concentrates on windows over 80 cycles, with a consistent
under-prediction bias, and it shows up even on training data, which rules
out both memorization and a simple train/test gap."

---

## Scene 9 — Integration and RECALL (10:00–11:00)

**ON SCREEN:** Section 7 ("Integration") — the end-to-end table and
`fig7_analog_speedup.png` next to the paper's Fig. 7 below it. Then Section 8
("RECALL Results") — the K-vs-MAPE table and `recall_results_muldiv.png` next
to the paper's Fig. 8/9 below it.

**SAY:**
"Integration is the paper's actual headline claim, measured directly: skip
RTL simulation, feed PACE's predicted activity into SCOPE's power model, and
check if the answer is still usable. `core` gets 10.27% power error this way,
`muldiv` gets 7.94% — both against a sanity baseline using true activity that
lands close to SCOPE's own reported number, confirming the integration code
itself is correct. Measured speedup — real wall-clock time, not estimated —
is 96 to 118x, after I found and fixed a measurement bug where unbatched
inference calls made PACE look slower than RTL simulation.

RECALL ran on 16 real PicoRV32 hardware configurations, every one actually
built and simulated. On `muldiv`, where configuration genuinely changes
power by up to 70%, active learning clearly beats random sampling — 1.2%
error at 8 labeled configs versus 8.3% for random. On `core`, the chosen
parameters barely move its power at all, so that comparison is reported as
inconclusive by construction, not glossed over as a win."

---

## Scene 10 — Limitations, Future Work, Close (11:00–11:45)

**ON SCREEN:** `README.md` "Findings worth knowing before touching this"
section, or `docs/project_guide.pdf` "Open issues and risks" section. End on
the repo's root folder view.

**SAY:**
"What's left: PACE's sequence-length error needs to close from 15-19% to the
paper's 1.7% — most likely a training-data-scale gap, not an architecture
one, since a plain ridge regression on token counts predicts length almost
as well as the full LSTM. And this is still one pilot core, PicoRV32 — the
paper's actual targets are Shakti C-class, Rocket+Gemmini, and an ARM
SSE-300 SoC. Porting this pipeline to Shakti C-class is the next step.

Everything shown here — code, data, and the full report with every number
and figure — is in this repository. Thank you."

---

## Shot List (quick reference for editing)

| # | Duration | Screen content | File / path |
|---|----------|-----------------|-------------|
| 1 | 0:30 | Paper title page → repo root | `Efficient_SoC_Power_Estimation_With_Machine_Learning.pdf` p.1 |
| 2 | 1:00 | Talking head / title slide | — |
| 3 | 1:45 | Paper Figs. 1–4 | `docs/evaluation_report.pdf` §4 (pages ~6–8) |
| 4 | 1:00 | README top + layout tree | `README.md` L1–80 |
| 5 | 2:00 | Scrolling through real code | `config/blocks.json` (full file), `scripts/run_scope.py` L125–201, `scripts/pace_model.py` (`PACEModel` class) |
| 6 | 1:30 | Terminal: pipeline run + two data dumps | `scripts/run_benchmark.sh`, `scripts/run_scope.py`, `data/scope_results/pilot_run_labels_liberty.json`, `data/pace_results/core/results.json` |
| 7 | 0:45 | SCOPE table + figures | `docs/evaluation_report.pdf` §5, or `docs/scope_scorecard.html` |
| 8 | 1:30 | PACE table + figures + baseline-correction callout | `docs/evaluation_report.pdf` §6 |
| 9 | 1:00 | Integration + RECALL tables/figures | `docs/evaluation_report.pdf` §7–8 |
| 10 | 0:45 | Limitations + close | `README.md` "Findings" section |

**Recording tips:**
- Record each scene as a separate clip; it's much easier to re-take one bad
  scene than a continuous 13-minute take.
- For Scene 6, a live terminal run is a real risk on camera (tool install
  paths, WSL quirks) — a pre-recorded clip of a known-good run is safer and
  still honest, since it's your own real run. The two data-dump commands
  (the `python3 -c` one-liner and the `cat`) are fast and safe to run live
  even if the full pipeline run isn't.
- In Scene 5, increase your editor's font size before recording — code at
  normal editing size is unreadable on a compressed video; 18-20pt is safer.
- Zoom in on figures/tables before narrating them — don't read a full page
  at readable-on-a-laptop zoom; the audience is watching a video, not a PDF.
