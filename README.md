# Efficient SoC Power Estimation

An open-source reproduction of **ML-Power** (Pandit, Dey, Raghunathan — *"Efficient
SoC Power Estimation With Machine Learning,"* IEEE TVLSI 2026), starting with its
**SCOPE** component (power-proxy selection + power-model training) on a small
pilot RISC-V core, before moving to the paper's real target designs.

The paper's own toolchain (Synopsys VCS + Spyglass, FreePDK45) is commercial and
license-gated. Everything here uses free, open tools instead: Verilator/Icarus for
RTL simulation, Yosys + the open SkyWater sky130 PDK for synthesis and real cell
power data, and `skglm` for the MCP-regularized regression SCOPE itself specifies.

## Status

SCOPE's pilot phase is done: a from-scratch simulation harness, eight microbenchmarks,
a real (not artificial) two-block partition of PicoRV32, feature extraction matching
the paper's exact feature definition, two independent power-label models (a synthetic
one and one grounded in real sky130 cell data), and a working, held-out-evaluated
implementation of Algorithm 1. Held-out results (sky130-grounded labels, test =
bitops + muldiv_mix): `core` R^2=0.79, MAPE=3.4%; `muldiv` R^2=0.29, MAPE=5.6%.
See `data/scope_results/` for the actual run outputs, or open
`docs/scope_scorecard.html` directly in a browser for a visual summary (held-out
R^2/MAPE charts, proxy-selection funnel, the actual selected proxy list). Next: port this same pipeline
to the paper's real target (Shakti C-class), then PACE.

## Layout

```
rtl/sim/              from-scratch Verilator/Icarus testbench (top.v, sim_memory.v)
                       -- written because PicoRV32's own testbench and riscv-tests
                       are both unusable here; see "Findings" below.
benchmarks/
  common/              minimal startup (start.S, link.ld) -- no CSR/trap-vector
                       setup, since PicoRV32 doesn't implement the standard
                       RISC-V privileged spec.
  train/<name>/main.c  hand-written microbenchmarks (arith, branchy, memstride,
                       callheavy, bitops, smoke, divheavy, muldiv_mix)
config/blocks.json     block partition: core vs muldiv (PicoRV32's pcpi_mul/
                       pcpi_div really are separate sub-modules -- not artificial)
scripts/
  run_benchmark.sh              compile + simulate one microbenchmark -> trace.vcd
  extract_features.py           trace.vcd -> SCOPE's per-block C x 2R_B feature matrix
  generate_power_labels.py      Milestone-A power labels (synthetic, deterministic
                                 per-bit weights)
  fetch_sky130_liberty.sh       fetch the real sky130_fd_sc_hd liberty file
  synth_picorv32_sky130.ys      Yosys synthesis against sky130 (Milestone B input)
  lib_power_model.py            parse the liberty file + synthesized netlist
  generate_power_labels_liberty.py   Milestone-B power labels (real sky130 cell
                                      capacitance/leakage)
  run_scope.py                  Algorithm 1: correlation-ordered MCP regression
                                 with cross-block proxy sharing, train/test split
data/                  generated (gitignored except data/scope_results/) -- see
                       "Reproducing" below
third_party/           git submodules: picorv32, riscv-tests, embench-iot
                       (+ gitignored, fetched: sky130_pdk liberty file)
```

## Environment

Everything runs in WSL2 Ubuntu. One-time setup:

```bash
# EDA tools (Verilator, Yosys, Icarus, GTKWave) -- prebuilt bundle, no sudo needed
# https://github.com/YosysHQ/oss-cad-suite-build/releases -> extract, add bin/ to PATH

# RISC-V GCC (xpack prebuilt, no sudo needed)
# https://github.com/xpack-dev-tools/riscv-none-elf-gcc-xpack/releases -> extract, add bin/ to PATH

python3 -m pip install --user numpy scipy pandas scikit-learn skglm pyvcd matplotlib

sudo apt install -y build-essential   # only step that needs sudo
```

## Reproducing

```bash
git submodule update --init --recursive

# 1. simulate every microbenchmark
for b in arith branchy memstride callheavy bitops smoke divheavy muldiv_mix; do
    scripts/run_benchmark.sh benchmarks/train/$b 500000
done

# 2. extract features
for b in arith branchy memstride callheavy bitops smoke divheavy muldiv_mix; do
    python3 scripts/extract_features.py --vcd build/$b/trace.vcd \
        --blocks config/blocks.json --out data/features/$b
done

# 3a. Milestone-A power labels (synthetic, fast, no synthesis needed)
python3 scripts/generate_power_labels.py \
    --benchmarks arith branchy memstride callheavy bitops smoke divheavy muldiv_mix --blocks core muldiv

# 3b. Milestone-B power labels (real sky130 cell data)
scripts/fetch_sky130_liberty.sh
yosys -s scripts/synth_picorv32_sky130.ys
python3 scripts/generate_power_labels_liberty.py \
    --liberty third_party/sky130_pdk/sky130_fd_sc_hd__tt_025C_1v80.lib \
    --netlist-json build/synth/picorv32_synth.json \
    --verilog-source third_party/picorv32/picorv32.v \
    --benchmarks arith branchy memstride callheavy bitops smoke divheavy muldiv_mix

# 4. run SCOPE (Algorithm 1), with a real held-out test split
#    (bitops has little muldiv activity but good core diversity; muldiv_mix
#    is genuinely muldiv-heavy, so held-out muldiv performance means something)
python3 scripts/run_scope.py \
    --benchmarks arith branchy memstride callheavy smoke divheavy \
    --test-benchmarks bitops muldiv_mix \
    --labels-root data/labels            # or data/labels_liberty
```

## Findings worth knowing before touching this

- **Vanilla riscv-tests do not run on PicoRV32.** Its shared startup code sets up
  standard RISC-V CSRs (e.g. `mtvec`) that PicoRV32 doesn't implement -- it uses its
  own non-standard IRQ mechanism instead of the privileged spec. Confirmed by
  instrumenting the RTL: it traps ~162 cycles in. Microbenchmarks here are
  hand-written C against a minimal custom `start.S` instead. riscv-tests stays
  vendored for later -- Shakti/Rocket are real privileged-spec cores.
- **PicoRV32's own testbench isn't usable for trace generation either** -- its
  default firmware bundles the entire built-in self-test suite and dumps every
  signal in the design for up to 1,000,000 cycles (one run produced a 245 MB trace
  for a trivial program). `rtl/sim/` is a minimal replacement.
- **The `core`/`muldiv` block split is real, not artificial**: PicoRV32 instantiates
  its multiply/divide logic (`picorv32_pcpi_mul`, `picorv32_pcpi_div`) as genuinely
  separate sub-modules. Confirmed in the VCD hierarchy and in the (non-flattened)
  Yosys netlist.
- **A naive nW-to-pJ leakage conversion (via an assumed clock period) is
  dimensionally clean but practically wrong** for Milestone B: RTL-level toggle
  counting only tracks a few thousand representative bits, not the full gate-level
  fanout a real tool like Spyglass propagates through, so it structurally
  undercounts dynamic energy by orders of magnitude. `generate_power_labels_liberty.py`
  documents the fix (a proportional leakage baseline instead of an absolute
  conversion) in its module docstring.
- **A held-out split can be "correct" and still meaningless.** The first split
  (test = bitops, memstride) reported muldiv R^2=0.11 -- but those two benchmarks
  barely exercise muldiv at all, so that number was mostly noise on a near-flat
  target. Swapping in muldiv_mix (genuinely muldiv-heavy, and using real div/rem,
  not just the mulh constant-division trick every other benchmark happens to hit)
  as one of the held-out benchmarks raised it to 0.29 -- a real evaluation, not just
  a bigger number. Worth checking what a held-out set actually contains, not just
  that it's disjoint from training.
