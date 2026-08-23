#!/usr/bin/env python3
"""Milestone-B power label generator: real sky130_fd_sc_hd cell data,
unit-consistent, instead of Milestone A's synthetic lognormal weights.
Writes to data/labels_liberty/ (Milestone A's data/labels/ is left
untouched for comparison).

Physical model, per block B, cycle t (energy in pJ, i.e. "power per
cycle" up to a constant -- see the clock-period note below):

    P_B(t) = leakage_B + sum_i( E_i * transition_i(t) ) + noise(t)

  E_i = 0.5 * C_i[pF] * V^2   -- switching energy for one toggle of bit i
  C_i = real average input-pin capacitance of whichever sky130 cell
        class bit i's toggle corresponds to: a flip-flop-family cell if
        i is a `reg` in the RTL, else a combinational cell -- both
        instance-count-weighted over what synthesis actually used in
        that block (see cell_histogram_from_json in lib_power_model.py).
  V   = 1.8 (the liberty corner is tt_025C_1v80)
  leakage_B = leakage_frac * R_B * mean(E_toggle_ff, E_toggle_comb)
              -- a baseline proportional to block size and the same real
              per-toggle energy scale, in the same spirit as Milestone A.

  Why not a literal nW-to-pJ conversion via clock period (nW * ns = pJ,
  dimensionally clean)? Tried it first -- it's physically wrong in a way
  that matters here: RTL-level toggle counting only tracks a few thousand
  representative signal bits, not the full gate-level fanout a real tool
  like Spyglass propagates through, so it structurally undercounts
  dynamic energy by orders of magnitude. Pairing that undercount with an
  absolute real leakage figure made leakage swamp 100% of the signal
  (measured: ~60 active bits/cycle * ~0.0035 pJ =~ 0.2 pJ of dynamic
  signal against ~258 pJ of leakage). The fix keeps what's genuinely
  real and load-bearing here -- per-toggle energy from actual sky130
  capacitance -- and makes the leakage baseline a documented proportional
  scale instead of an absolute unit conversion that doesn't hold up
  without full gate-level activity propagation (a Milestone C problem).

Register vs. wire classification comes from the Verilog source (VCD var
types are unreliable -- Verilator normalizes everything to "wire").
"""
import argparse
import hashlib
import json
import os
import re

import numpy as np
from scipy import sparse

from lib_power_model import parse_liberty, cell_histogram_from_json

VOLTAGE = 1.8
FF_CELL_RE = re.compile(r"(dfxtp|dfrtp|dfstp|edfxtp|sdfxtp|sedfxtp)")


def extract_register_names(verilog_path, module_names):
    """Base signal names declared as `reg` inside the given modules of a
    Verilog source file. Used to classify RTL trace columns as
    register-like (flip-flop-backed) vs. wire-like (combinational)."""
    text = open(verilog_path, "r", errors="replace").read()
    reg_names = set()
    reg_decl_re = re.compile(r"^\s*reg\b[^;]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*(\[[^\]]*\])?\s*;", re.M)

    for mod in module_names:
        m = re.search(rf"\bmodule\s+{re.escape(mod)}\b.*?\bendmodule\b", text, re.S)
        if not m:
            continue
        body = m.group(0)
        for decl in re.finditer(r"^\s*reg\b(.*?);", body, re.M):
            names_part = decl.group(1)
            # strip a leading bit-range like [31:0], then split identifiers
            names_part = re.sub(r"^\s*\[[^\]]*\]", "", names_part)
            for ident in re.split(r",", names_part):
                ident = ident.strip()
                ident = re.sub(r"\[[^\]]*\]", "", ident).strip()
                if ident:
                    reg_names.add(ident)
    return reg_names


def column_base_name(col):
    """'top.cpu.reg_pc[3]' -> 'reg_pc'; 'top.cpu.mem_valid' -> 'mem_valid'."""
    leaf = col.rsplit(".", 1)[-1]
    return re.sub(r"\[\d+\]$", "", leaf)


def block_class_capacitance(hist, cells):
    """(avg_ff_cap_pF, avg_comb_cap_pF, total_leakage_nW) for one block's
    cell histogram, all instance-count-weighted over real liberty data."""
    ff_cap_num, ff_count = 0.0, 0
    comb_cap_num, comb_count = 0.0, 0
    total_leak = 0.0

    for ctype, count in hist.items():
        info = cells.get(ctype)
        if info is None:
            continue
        total_leak += info["leakage_nW"] * count
        if FF_CELL_RE.search(ctype):
            ff_cap_num += info["cap_pF"] * count
            ff_count += count
        else:
            comb_cap_num += info["cap_pF"] * count
            comb_count += count

    avg_ff = ff_cap_num / ff_count if ff_count else comb_cap_num / max(comb_count, 1)
    avg_comb = comb_cap_num / comb_count if comb_count else avg_ff
    return avg_ff, avg_comb, total_leak


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--liberty", required=True)
    ap.add_argument("--netlist-json", required=True)
    ap.add_argument("--verilog-source", required=True)
    ap.add_argument("--features-root", default="data/features")
    ap.add_argument("--labels-root", default="data/labels_liberty")
    ap.add_argument("--benchmarks", nargs="+", required=True)
    ap.add_argument("--blocks", nargs="+", default=["core", "muldiv"])
    ap.add_argument("--leakage-frac", type=float, default=0.1,
                     help="leakage baseline as a fraction of R_B * typical per-toggle energy (see module docstring)")
    ap.add_argument("--noise-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cells = parse_liberty(args.liberty)
    hist = cell_histogram_from_json(args.netlist_json, submodule_names={"picorv32_pcpi_mul", "picorv32_pcpi_div"})
    block_hist = {"core": hist["top"], "muldiv": hist["submodules"]}

    reg_names = extract_register_names(
        args.verilog_source, module_names=["picorv32", "picorv32_pcpi_mul", "picorv32_pcpi_div"]
    )
    print(f"found {len(reg_names)} register base names in {args.verilog_source}")

    block_info = {}
    for block in args.blocks:
        avg_ff, avg_comb, total_leak = block_class_capacitance(block_hist[block], cells)
        e_ff = 0.5 * avg_ff * VOLTAGE ** 2
        e_comb = 0.5 * avg_comb * VOLTAGE ** 2

        with open(os.path.join(args.features_root, args.benchmarks[0], f"{block}_columns.json")) as f:
            R_B = len(json.load(f))
        leakage_pJ_per_cycle = args.leakage_frac * R_B * (e_ff + e_comb) / 2

        block_info[block] = {
            "avg_ff_cap_pF": avg_ff, "avg_comb_cap_pF": avg_comb,
            "E_toggle_ff_pJ": e_ff, "E_toggle_comb_pJ": e_comb,
            "total_leakage_nW": total_leak, "R_B": R_B, "leakage_pJ_per_cycle": leakage_pJ_per_cycle,
        }
        print(f"[{block}] avg FF cap={avg_ff:.5f} pF (E={e_ff:.5f} pJ/toggle), "
              f"avg comb cap={avg_comb:.5f} pF (E={e_comb:.5f} pJ/toggle), "
              f"real leakage ratio vs core={total_leak:.2f} nW -> baseline {leakage_pJ_per_cycle:.4f} pJ/cycle "
              f"({args.leakage_frac:.0%} of R_B * typical E_toggle)")

    weights_root = os.path.join(args.labels_root, "_weights")
    os.makedirs(weights_root, exist_ok=True)
    with open(os.path.join(weights_root, "block_info.json"), "w") as f:
        json.dump(block_info, f, indent=2)

    for bench in args.benchmarks:
        out_dir = os.path.join(args.labels_root, bench)
        os.makedirs(out_dir, exist_ok=True)
        feature_dir = os.path.join(args.features_root, bench)

        for block in args.blocks:
            X = sparse.load_npz(os.path.join(feature_dir, f"{block}.npz"))
            with open(os.path.join(feature_dir, f"{block}_columns.json")) as f:
                columns = json.load(f)
            R_B = len(columns)
            transitions = X[:, :R_B]

            info = block_info[block]
            is_reg = np.array([column_base_name(c) in reg_names for c in columns])
            weights = np.where(is_reg, info["E_toggle_ff_pJ"], info["E_toggle_comb_pJ"])

            activity_energy = np.asarray(transitions.dot(weights)).flatten()
            power = info["leakage_pJ_per_cycle"] + activity_energy

            rng = np.random.default_rng(args.seed)
            noise = rng.normal(0.0, args.noise_frac * (power.std() + 1e-9), size=power.shape[0])
            power = np.clip(power + noise, a_min=0.0, a_max=None)

            np.save(os.path.join(out_dir, f"power_{block}.npy"), power)
            print(f"[{bench}/{block}] C={power.shape[0]} reg_bits={is_reg.sum()}/{R_B} "
                  f"power(pJ/cycle): min={power.min():.2f} median={np.median(power):.2f} max={power.max():.2f}")


if __name__ == "__main__":
    main()
