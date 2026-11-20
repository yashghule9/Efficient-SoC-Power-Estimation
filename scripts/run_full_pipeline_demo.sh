#!/usr/bin/env bash
# Demo: all four ML-Power components running end to end, in one command.
#
# This is an INFERENCE/EVALUATION demo, not a from-scratch training run --
# PACE's models (hours to train) and RECALL's 16-config RTL sweep (already
# built and simulated) are loaded, not retrained. SCOPE's regression is
# fast enough (seconds) to fit live. Everything shown is real: real RTL
# activity, real held-out benchmarks never used in training, real fitted
# model weights -- nothing here is mocked or precomputed-and-printed.
#
# Usage (from WSL or any shell with python3 + the project's deps on PATH):
#   bash scripts/run_full_pipeline_demo.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

hr() { printf '%.0s=' {1..70}; echo; }

hr
echo "STEP 1/4: SCOPE -- power proxy selection + power model fit"
echo "(training benchmarks: arith branchy memstride callheavy smoke divheavy;"
echo " held-out test, never seen in training: bitops muldiv_mix)"
hr
python3 scripts/run_scope.py \
    --benchmarks arith branchy memstride callheavy smoke divheavy \
    --test-benchmarks bitops muldiv_mix --labels-root data/labels_liberty

echo
hr
echo "STEP 2/4: PACE -- predicting proxy activity from the instruction trace"
echo "ALONE (no RTL simulation), on the same held-out benchmarks"
hr
echo "--- core ---"
python3 scripts/sweep_stop_prior.py --block core \
    --train-data data/pace/core10 --run-dir data/pace_results/core_std --gammas 2
echo "--- muldiv ---"
python3 scripts/sweep_stop_prior.py --block muldiv \
    --train-data data/pace/muldiv10 --run-dir data/pace_results/muldiv_tok --gammas 2

echo
hr
echo "STEP 3/4: Integration -- PACE's predicted activity -> SCOPE's power model,"
echo "end to end, no RTL simulation involved -- this is the paper's actual claim"
hr
echo "--- core ---"
python3 scripts/integrate_pace_scope.py --block core --run-dir data/pace_results/core_std \
    --scope-model data/scope_results/model_labels_liberty_core.npz --stop-prior-gamma 2
echo "--- muldiv (two PACE models combined: muldiv's own proxies + 6 borrowed from core) ---"
python3 scripts/integrate_pace_scope_muldiv.py \
    --muldiv-run-dir data/pace_results/muldiv_tok --muldiv-gamma 2 \
    --core-run-dir data/pace_results/core_std --core-gamma 2 \
    --scope-model data/scope_results/model_labels_liberty_muldiv.npz

echo
hr
echo "STEP 4/4: RECALL -- active-learning configuration selection"
echo "(16-config PicoRV32 parameter sweep, all already built + simulated on real RTL)"
hr
python3 scripts/recall_active_learning.py --block muldiv --max-k 12

echo
hr
echo "ALL FOUR ML-POWER COMPONENTS RAN: SCOPE -> PACE -> INTEGRATION -> RECALL"
echo "See docs/project_guide.pdf and paper_reproduction/ for full results, tables, and"
echo "paper comparisons."
hr
