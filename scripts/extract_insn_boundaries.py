#!/usr/bin/env python3
"""Extract instruction-issue cycle boundaries from an RTL trace -- the
piece that lets PACE's transaction windows (Spike, address-independent
instruction order) be aligned to the RTL's actual cycle-level activity
(scripts/extract_features.py only stores per-bit *transitions*, not raw
values, so it can't answer "which cycle was the k-th instruction
issued on" -- this is a small, separate pass over the same VCD for
exactly that).

Originally watched mem_valid & mem_ready & mem_instr (any completed
instruction-fetch bus transaction) -- but PicoRV32 speculatively fetches
the sequential next instruction (PC+4) before a branch/jump resolves,
and discards it if the branch is taken; that discarded fetch still
completes a bus transaction, so it was being counted as a dynamic
instruction Spike never actually executes. Confirmed by diffing RTL
fetch addresses against Spike's committed-PC sequence: RTL had an extra
fetch to PC+4 immediately after almost every taken branch, and it was
worst (~16% drift) on the most loop-heavy benchmark (memstride), not the
most muldiv-heavy one as first guessed in the PACE dataset builder's
docstring.

Fixed by watching `launch_next_insn` instead -- PicoRV32's own internal
"this instruction is really being issued" signal (picorv32.v: asserted
only when cpu_state==fetch && decoder_trigger, i.e. after the fetched
instruction has actually been accepted into decode, not merely
fetched). Verified exact parity with Spike's instruction count on every
benchmark checked, including the worst-drift case (memstride: 2170 vs
2170, zero mismatch, vs. 2514 counted by the old fetch-bus signal).

Usage:
    python3 scripts/extract_insn_boundaries.py --vcd build/arith/trace.vcd --out data/features/arith/insn_cycles.npy
"""
import argparse

import numpy as np

WATCH = {"top.cpu.launch_next_insn"}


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
        if len(watch_id) != len(WATCH):
            raise SystemExit(f"expected {len(WATCH)} watched signal(s), found {len(watch_id)}: {watch_id}")

        # Timestamp-batched: every value change belongs to the current
        # simulation instant (marked by the preceding "#<time>" line).
        # launch_next_insn updates on the same clock edge as `clk` itself
        # (it's derived from registered state) and must be applied before
        # checking its value; checking inline per-line risks reading a
        # stale value if it's dumped after clk at that instant.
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
