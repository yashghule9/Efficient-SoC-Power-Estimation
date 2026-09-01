#!/usr/bin/env python3
"""Extract instruction-fetch cycle boundaries from an RTL trace -- the
piece that lets PACE's transaction windows (Spike, address-independent
instruction order) be aligned to the RTL's actual cycle-level activity
(scripts/extract_features.py only stores per-bit *transitions*, not raw
values, so it can't answer "which cycle was the k-th instruction
fetched on" -- this is a small, separate pass over the same VCD for
exactly that).

An instruction fetch completes on any cycle where mem_valid & mem_ready
& mem_instr are all 1 (PicoRV32's native memory interface, see
rtl/sim/top.v). The k-th True cycle index is the fetch cycle of the k-th
dynamic instruction, in the same program order Spike traced.

Usage:
    python3 scripts/extract_insn_boundaries.py --vcd build/arith/trace.vcd --out data/features/arith/insn_cycles.npy
"""
import argparse

import numpy as np

WATCH = {"top.cpu.mem_valid", "top.cpu.mem_ready", "top.cpu.mem_instr"}


def extract(vcd_path, clk_path="top.clk"):
    scope_stack = []
    id_width = {}
    watch_id = {}   # sig_id -> name, for the 3 watched signals
    clk_id = None

    with open(vcd_path, "r", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("$scope"):
                scope_stack.append(line.split()[2])
            elif line.startswith("$upscope"):
                scope_stack.pop()
            elif line.startswith("$var"):
                parts = line.split()
                width = int(parts[2])
                sig_id = parts[3]
                name = parts[4]
                full_path = ".".join(scope_stack + [name])
                id_width[sig_id] = width
                if full_path == clk_path:
                    clk_id = sig_id
                elif full_path in WATCH:
                    watch_id[sig_id] = full_path
            elif line.startswith("$enddefinitions"):
                break

        if clk_id is None:
            raise SystemExit(f"clock signal '{clk_path}' not found")
        if len(watch_id) != 3:
            raise SystemExit(f"expected 3 watched signals, found {len(watch_id)}: {watch_id}")

        # Timestamp-batched: every value change belongs to the current
        # simulation instant (marked by the preceding "#<time>" line).
        # Signals that update on the same clock edge as `clk` itself
        # (mem_valid/mem_ready/mem_instr all do -- they're registered)
        # must be applied together before checking the AND condition;
        # checking inline per-line risks reading a stale value for
        # whichever signal happens to be dumped after clk at that instant.
        cur = {name: 0 for name in WATCH}
        pending = {}   # sig_id -> new value, changes queued for the current timestamp
        fetch_cycles = []
        cyc = -1
        prev_clk = 0

        def flush_pending():
            nonlocal cyc, prev_clk
            clk_changed = clk_id in pending
            for sig_id, v in pending.items():
                if sig_id in watch_id:
                    cur[watch_id[sig_id]] = v
            if clk_changed:
                new_clk = pending[clk_id]
                if prev_clk == 0 and new_clk == 1:
                    cyc += 1
                    if all(cur.values()):
                        fetch_cycles.append(cyc)
                prev_clk = new_clk
            pending.clear()

        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if line[0] == "#":
                flush_pending()
                continue
            if line[0] in "bB":
                sp = line.find(" ")
                bits, sig_id = line[1:sp], line[sp + 1:]
                if sig_id == clk_id or sig_id in watch_id:
                    pending[sig_id] = 1 if bits[-1] == "1" else 0
            else:
                val, sig_id = line[0], line[1:]
                if sig_id == clk_id or sig_id in watch_id:
                    pending[sig_id] = 1 if val == "1" else 0
        flush_pending()

    return np.array(fetch_cycles, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vcd", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clk", default="top.clk")
    args = ap.parse_args()

    fetch_cycles = extract(args.vcd, args.clk)
    np.save(args.out, fetch_cycles)
    print(f"{len(fetch_cycles)} instruction fetches -> {args.out}")
    if len(fetch_cycles):
        print(f"  first fetch at cycle {fetch_cycles[0]}, last at {fetch_cycles[-1]}")


if __name__ == "__main__":
    main()
