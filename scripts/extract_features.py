#!/usr/bin/env python3
"""Turn a VCD activity trace into SCOPE's per-block feature matrices.

Per Sec. III-A.1 of the ML-Power paper: for a block B with R_B signal
bits over C simulation cycles, the feature set is a C x 2*R_B matrix --
individual bit-level transitions, plus the boolean AND of each bit's
current-cycle transition with its own previous-cycle transition
("temporal features"). Sampling is once per rising edge of the clock
(cyclewise activity), not per VCD timestamp.

Usage:
    python scripts/extract_features.py \
        --vcd build/arith/trace.vcd \
        --blocks config/blocks.json \
        --out data/features/arith \
        [--clk top.clk]

Writes one <block>.npz (scipy sparse CSR, shape C x 2*R_B) and one
<block>_columns.json (the R_B signal-bit names, in column order -- the
first half of the matrix's columns; the second half repeats the same
names as "<name>__temporal") per block.
"""
import argparse
import json
import os

import numpy as np
from scipy import sparse


def load_blocks(blocks_path):
    with open(blocks_path) as f:
        cfg = json.load(f)
    blocks = {}
    for name, spec in cfg["blocks"].items():
        blocks[name] = {
            "include": list(spec.get("include_scopes", [])),
            "exclude": list(spec.get("exclude_scopes", [])),
        }
    return blocks


def scope_matches(path, prefixes):
    for p in prefixes:
        if path == p or path.startswith(p + "."):
            return True
    return False


def assign_block(path, blocks):
    """Return the block name this signal path belongs to, or None."""
    for name, spec in blocks.items():
        if scope_matches(path, spec["include"]) and not scope_matches(path, spec["exclude"]):
            return name
    return None


def parse_vcd(vcd_path, blocks, clk_path):
    """Single streaming pass over the VCD: header defines signal->block
    assignment and per-bit column indices; the value-change section is
    sampled once per posedge of `clk_path`.

    Returns:
        block_columns: {block_name: [column_name, ...]}
        block_cycles:  {block_name: np.ndarray[C, R_B] uint8}
    """
    scope_stack = []
    id_width = {}
    id_block_bits = {}   # sig_id -> list of (block_name, local_col_idx, bit_idx)
    block_columns = {}   # block_name -> [column_name, ...]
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

                block = assign_block(full_path, blocks)
                if block is not None:
                    cols = block_columns.setdefault(block, [])
                    bits = []
                    if width == 1:
                        cols.append(full_path)
                        bits.append((block, len(cols) - 1, 0))
                    else:
                        for b in range(width):
                            cols.append(f"{full_path}[{b}]")
                            bits.append((block, len(cols) - 1, b))
                    id_block_bits.setdefault(sig_id, []).extend(bits)
            elif line.startswith("$enddefinitions"):
                break

        if clk_id is None:
            raise SystemExit(f"clock signal '{clk_path}' not found in {vcd_path}")

        cur = {name: np.zeros(len(cols), dtype=np.uint8) for name, cols in block_columns.items()}
        rows = {name: [] for name in block_columns}
        prev_clk = "0"

        for line in f:
            line = line.rstrip("\n")
            if not line or line[0] == "#":
                continue
            if line[0] in "bB":
                sp = line.find(" ")
                bits_str = line[1:sp]
                sig_id = line[sp + 1:]
                width = id_width.get(sig_id)
                if width is None:
                    continue
                bits_str = (
                    bits_str.replace("x", "0").replace("X", "0")
                    .replace("z", "0").replace("Z", "0")
                )
                bits_str = bits_str.rjust(width, "0")[-width:]
                for block, col_idx, bit_idx in id_block_bits.get(sig_id, ()):
                    cur[block][col_idx] = 1 if bits_str[width - 1 - bit_idx] == "1" else 0
                if sig_id == clk_id:
                    new_clk = bits_str[-1]
                    if prev_clk == "0" and new_clk == "1":
                        for name in block_columns:
                            rows[name].append(cur[name].copy())
                    prev_clk = new_clk
            else:
                val, sig_id = line[0], line[1:]
                v = np.uint8(1) if val == "1" else np.uint8(0)
                for block, col_idx, _ in id_block_bits.get(sig_id, ()):
                    cur[block][col_idx] = v
                if sig_id == clk_id:
                    new_clk = "1" if val == "1" else "0"
                    if prev_clk == "0" and new_clk == "1":
                        for name in block_columns:
                            rows[name].append(cur[name].copy())
                    prev_clk = new_clk

    block_cycles = {
        name: (np.stack(rows[name], axis=0) if rows[name] else np.zeros((0, len(block_columns[name])), dtype=np.uint8))
        for name in block_columns
    }
    return block_columns, block_cycles


def build_feature_matrix(cycle_bits):
    """cycle_bits: (C, R_B) uint8 array of sampled bit values per cycle.
    Returns a (C, 2*R_B) sparse {0,1} matrix: [transitions | temporal AND].
    """
    C, R_B = cycle_bits.shape
    if C == 0:
        return sparse.csr_matrix((0, 2 * R_B), dtype=np.uint8)

    prev = np.vstack([cycle_bits[0:1], cycle_bits[:-1]])
    transitions = (cycle_bits ^ prev).astype(np.uint8)
    transitions[0, :] = 0  # no prior cycle to compare the first sample against

    temporal = np.zeros_like(transitions)
    temporal[1:, :] = transitions[1:, :] & transitions[:-1, :]

    return sparse.csr_matrix(np.hstack([transitions, temporal]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vcd", required=True)
    ap.add_argument("--blocks", required=True, help="config/blocks.json")
    ap.add_argument("--out", required=True, help="output directory for this benchmark")
    ap.add_argument("--clk", default="top.clk")
    args = ap.parse_args()

    blocks = load_blocks(args.blocks)
    block_columns, block_cycles = parse_vcd(args.vcd, blocks, args.clk)

    os.makedirs(args.out, exist_ok=True)
    for name in blocks:
        cols = block_columns.get(name, [])
        cycles = block_cycles.get(name, np.zeros((0, 0), dtype=np.uint8))
        C, R_B = cycles.shape
        X = build_feature_matrix(cycles)

        sparse.save_npz(os.path.join(args.out, f"{name}.npz"), X)
        with open(os.path.join(args.out, f"{name}_columns.json"), "w") as f:
            json.dump(cols, f, indent=2)

        density = X.nnz / (X.shape[0] * X.shape[1]) if X.shape[0] * X.shape[1] else 0.0
        print(f"[{name}] C={C} cycles, R_B={R_B} bits -> X shape {X.shape}, "
              f"density={density:.4%}, nnz={X.nnz}")


if __name__ == "__main__":
    main()
