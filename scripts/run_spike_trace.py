#!/usr/bin/env python3
"""Compile one microbenchmark against the Spike-friendly link script and
run it through Spike to get its dynamic (executed-order) instruction
trace -- the transaction-level source PACE's tokenizer consumes.

We don't use riscv-tests' tohost convention (see README "Findings"), so
there's no clean signal for "the program is done" -- we stop at the
first ebreak (same convention rtl/sim/top.v uses to end an RTL run) or
an instruction budget, whichever comes first.

Usage:
    python3 scripts/run_spike_trace.py benchmarks/train/arith --max-instructions 2000000
"""
import argparse
import os
import re
import subprocess

SPIKE_BASE = 0x00010000
COMMIT_RE = re.compile(r"^core\s+\d+:\s+(0x[0-9a-f]+)\s+\((0x[0-9a-f]+)\)")


def compile_for_spike(bench_dir, out_dir, root):
    name = os.path.basename(os.path.normpath(bench_dir))
    os.makedirs(out_dir, exist_ok=True)
    elf_path = os.path.join(out_dir, f"{name}.elf")
    cmd = [
        "riscv-none-elf-gcc", "-march=rv32im", "-mabi=ilp32", "-mcmodel=medany",
        "-ffreestanding", "-nostdlib", "-nostartfiles", "-O1",
        "-T", os.path.join(root, "benchmarks/common/link_spike.ld"),
        os.path.join(root, "benchmarks/common/start.S"),
        os.path.join(bench_dir, "main.c"),
        "-o", elf_path,
    ]
    subprocess.run(cmd, check=True)
    return elf_path


def run_spike(elf_path, max_instructions):
    cmd = [
        "spike", "--isa=rv32im", f"-m{SPIKE_BASE:#x}:0x100000",
        "-l", "--log-commits", f"--instructions={max_instructions}", elf_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.stdout + result.stderr


def parse_trace(log_text):
    """Ordered list of (pc, instruction_word) for our program's own code
    (pc >= SPIKE_BASE, skipping spike's bootrom stub), stopping at the
    first ebreak."""
    words = []
    for line in log_text.splitlines():
        m = COMMIT_RE.match(line)
        if not m:
            continue
        pc = int(m.group(1), 16)
        word = int(m.group(2), 16)
        if pc < SPIKE_BASE:
            continue
        words.append((pc, word))
        if (word & 0xFFFFFFFF) == 0x00100073:  # ebreak
            break
    return words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench_dir")
    ap.add_argument("--max-instructions", type=int, default=2_000_000)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    name = os.path.basename(os.path.normpath(args.bench_dir))
    out_dir = args.out_dir or os.path.join(root, "build/spike", name)

    elf_path = compile_for_spike(args.bench_dir, out_dir, root)
    log_text = run_spike(elf_path, args.max_instructions)
    words = parse_trace(log_text)

    print(f"[{name}] {len(words)} dynamic instructions executed (ending at ebreak)")
    if words:
        print(f"  first: pc={words[0][0]:#x} word={words[0][1]:#010x}")
        print(f"  last:  pc={words[-1][0]:#x} word={words[-1][1]:#010x}")

    trace_path = os.path.join(out_dir, "spike_trace.txt")
    with open(trace_path, "w") as f:
        for pc, word in words:
            f.write(f"{pc:08x} {word:08x}\n")
    print(f"wrote {trace_path}")


if __name__ == "__main__":
    main()
