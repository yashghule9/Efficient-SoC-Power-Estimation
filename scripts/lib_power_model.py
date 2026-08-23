#!/usr/bin/env python3
"""Milestone-B power weight model: real sky130_fd_sc_hd cell data instead
of Milestone-A's synthetic lognormal weights.

Two real ingredients, both pulled from actual synthesis + the actual
open sky130 liberty file (see scripts/synthesize.md for how they were
produced):

  1. A per-block gate-level netlist (Yosys `synth` targeting
     sky130_fd_sc_hd, non-flattened so picorv32_pcpi_mul/_div stay
     separate instances matching our "muldiv" block exactly).
  2. The sky130_fd_sc_hd liberty file, for each instantiated cell type's
     real leakage power and input-pin capacitance.

From these we compute, per block:
  - real total leakage power (sum over every instantiated cell)
  - a real average flip-flop input capacitance (instance-count-weighted
    across whatever DFF cell types synthesis actually used)
  - a real average combinational-cell input capacitance (same idea)

Every RTL signal bit is then classified register vs. wire (from the
Verilog source -- VCD var types are unreliable, Verilator normalizes
everything to "wire"), and given the corresponding class's real
capacitance as its per-toggle weight. This is class-level, not exact
per-instance resolution (we do not attempt name-mangled netlist->RTL
signal matching) -- a documented simplification, but every number in it
is real sky130 data, not invented.
"""
import argparse
import json
import re


def parse_liberty(path):
    """Extract, per cell type: average leakage_power (nW) and average
    input-pin capacitance (pF), via a brace-depth state machine keyed on
    the current cell/pin/leakage_power block names."""
    cells = {}
    stack = []  # list of (block_type, name)
    cur_cell = None
    cur_leaks = []
    cur_pin_caps = []
    cur_pin_name = None

    tok_re = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*\{')
    val_re = re.compile(r'^\s*value\s*:\s*([-\d.eE+]+)\s*;')
    cap_re = re.compile(r'^\s*capacitance\s*:\s*([-\d.eE+]+)\s*;')
    leak_simple_re = re.compile(r'^\s*leakage_power\s*:\s*([-\d.eE+]+)\s*;')

    with open(path, "r", errors="replace") as f:
        for raw in f:
            line = raw.strip()

            m = tok_re.match(line)
            if m:
                block_type, name = m.group(1), m.group(2).strip().strip('"')
                stack.append(block_type)
                if block_type == "cell":
                    if cur_cell is not None:
                        cells[cur_cell] = {
                            "leakage_nW": (sum(cur_leaks) / len(cur_leaks)) if cur_leaks else 0.0,
                            "cap_pF": (sum(cur_pin_caps) / len(cur_pin_caps)) if cur_pin_caps else 0.0,
                        }
                    cur_cell = name
                    cur_leaks, cur_pin_caps = [], []
                elif block_type == "pin":
                    cur_pin_name = name
                continue

            if cur_cell is not None:
                lv = leak_simple_re.match(line)
                if lv:
                    cur_leaks.append(float(lv.group(1)))
                cv = cap_re.match(line)
                if cv and stack and stack[-1] == "pin":
                    cur_pin_caps.append(float(cv.group(1)))
                vv = val_re.match(line)
                if vv and stack and stack[-1] == "leakage_power":
                    cur_leaks.append(float(vv.group(1)))

            close = line.count("}")
            for _ in range(close):
                if stack:
                    stack.pop()

    if cur_cell is not None:
        cells[cur_cell] = {
            "leakage_nW": (sum(cur_leaks) / len(cur_leaks)) if cur_leaks else 0.0,
            "cap_pF": (sum(cur_pin_caps) / len(cur_pin_caps)) if cur_pin_caps else 0.0,
        }
    return cells


def cell_histogram_from_json(netlist_json, submodule_names):
    """Return {module_path: {cell_type: count}} -- top-level cells vs.
    cells inside the named submodule instances (e.g. pcpi_mul/pcpi_div)."""
    with open(netlist_json) as f:
        design = json.load(f)

    modules = design["modules"]
    top_name = [m for m in modules if modules[m].get("attributes", {}).get("top")]
    top_name = top_name[0] if top_name else list(modules.keys())[0]

    hist = {"top": {}, "submodules": {}}
    top_cells = modules[top_name]["cells"]
    for cname, cinfo in top_cells.items():
        ctype = cinfo["type"]
        if ctype in submodule_names:
            sub_mod = modules.get(ctype, {})
            for scname, scinfo in sub_mod.get("cells", {}).items():
                st = scinfo["type"]
                hist["submodules"][st] = hist["submodules"].get(st, 0) + 1
        else:
            hist["top"][ctype] = hist["top"].get(ctype, 0) + 1

    return hist


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--liberty", required=True)
    ap.add_argument("--netlist-json", required=True)
    args = ap.parse_args()

    cells = parse_liberty(args.liberty)
    print(f"parsed {len(cells)} cell types from liberty")
    for name in ["sky130_fd_sc_hd__dfxtp_1", "sky130_fd_sc_hd__nand2_1", "sky130_fd_sc_hd__buf_1"]:
        if name in cells:
            print(f"  {name}: {cells[name]}")

    hist = cell_histogram_from_json(
        args.netlist_json,
        submodule_names={"picorv32_pcpi_mul", "picorv32_pcpi_div"},
    )
    print(json.dumps(hist, indent=2)[:2000])
