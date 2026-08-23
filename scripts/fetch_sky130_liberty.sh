#!/usr/bin/env bash
# Fetch the real sky130_fd_sc_hd standard-cell liberty file (timing +
# power data) used for Milestone-B synthesis. No PDK installer needed --
# this is the same plain-text .lib file OpenROAD-flow-scripts vendors
# directly in its repo for CI, fetched straight from there.
#
# (volare, the usual PDK installer, depends on the `gh` CLI in a way that
# fails ungracefully in some WSL setups -- see scripts/synth_picorv32_sky130.ys
# for context. This sidesteps it entirely.)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$ROOT/third_party/sky130_pdk"
mkdir -p "$OUT_DIR"

curl -sL \
  https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib \
  -o "$OUT_DIR/sky130_fd_sc_hd__tt_025C_1v80.lib"

echo "wrote $OUT_DIR/sky130_fd_sc_hd__tt_025C_1v80.lib"
