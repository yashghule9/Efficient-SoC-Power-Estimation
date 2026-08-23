#!/usr/bin/env bash
# Build one bare-metal PicoRV32 microbenchmark and simulate it with
# Verilator, producing a per-cycle activity trace (VCD -- switch to
# --trace-fst once liblz4-dev is installed, see README note).
#
# Usage:
#   scripts/run_benchmark.sh <benchmark-dir> [max_cycles]
#
# Example:
#   scripts/run_benchmark.sh benchmarks/train/smoke 200000
#
# <benchmark-dir> must contain a main.c with int main(void). Output lands
# in build/<name>/{*.elf,*.hex,trace.vcd}.

set -euo pipefail

BENCH_DIR="$1"
MAX_CYCLES="${2:-200000}"
NAME="$(basename "$BENCH_DIR")"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/build/$NAME"
RTL="$ROOT/rtl/sim"
PICORV32="$ROOT/third_party/picorv32/picorv32.v"
COMMON="$ROOT/benchmarks/common"

mkdir -p "$OUT"

echo "[1/4] compiling $NAME"
riscv-none-elf-gcc -march=rv32im -mabi=ilp32 -mcmodel=medany \
    -ffreestanding -nostdlib -nostartfiles -O1 \
    -T "$COMMON/link.ld" "$COMMON/start.S" "$BENCH_DIR/main.c" \
    -o "$OUT/$NAME.elf"

echo "[2/4] converting to memory image"
riscv-none-elf-objcopy -O verilog "$OUT/$NAME.elf" "$OUT/$NAME.hex"

echo "[3/4] building Verilator model (cached across runs via -Mdir)"
verilator --binary --trace -Wno-fatal -Wno-WIDTHTRUNC -Wno-WIDTHEXPAND \
    --top-module top -Mdir "$OUT/obj_dir" \
    "$RTL/top.v" "$RTL/sim_memory.v" "$PICORV32" \
    > "$OUT/verilator_build.log" 2>&1

echo "[4/4] simulating"
( cd "$OUT" && ./obj_dir/Vtop +firmware="$NAME.hex" +trace +max_cycles="$MAX_CYCLES" )

echo "done -> $OUT/trace.vcd"
