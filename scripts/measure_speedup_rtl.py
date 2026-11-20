#!/usr/bin/env python3
"""RTL-side timing for scripts/measure_speedup_combine.py (run inside WSL,
where the Verilator binary actually runs): Verilator simulation (reusing
the already-built model -- one-time compilation not counted, same
convention the paper uses) + feature extraction + SCOPE power-model
evaluation.

Usage:
    python3 scripts/measure_speedup_rtl.py --bench bitops --block core \
        --scope-model data/scope_results/model_labels_liberty_core.npz
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--block", default="core")
    ap.add_argument("--scope-model", required=True)
    args = ap.parse_args()

    obj_dir = os.path.join(ROOT, "build", args.bench, "obj_dir")
    hex_path = os.path.join(ROOT, "build", args.bench, f"{args.bench}.hex")
    vcd_dir = os.path.join(ROOT, "build", "_speedup_tmp")
    os.makedirs(vcd_dir, exist_ok=True)

    t0 = time.time()
    subprocess.run([os.path.join(obj_dir, "Vtop"), f"+firmware={hex_path}", "+trace", "+max_cycles=500000"],
                    cwd=vcd_dir, check=True, capture_output=True)
    t_sim = time.time() - t0

    t0 = time.time()
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts/extract_features.py"),
                     "--vcd", os.path.join(vcd_dir, "trace.vcd"), "--blocks", os.path.join(ROOT, "config/blocks.json"),
                     "--out", os.path.join(vcd_dir, "features")], check=True, capture_output=True)
    t_feat = time.time() - t0

    d = np.load(os.path.join(ROOT, args.scope_model), allow_pickle=True)
    names, coef, intercept = list(d["feature_names"]), d["coef"], float(d["intercept"])
    X = sparse.load_npz(os.path.join(vcd_dir, "features", f"{args.block}.npz"))
    cols = json.load(open(os.path.join(vcd_dir, "features", f"{args.block}_columns.json")))
    R_B = len(cols)
    col_idx = {c: i for i, c in enumerate(cols)}
    t0 = time.time()
    feat_cols = []
    for n in names:
        sig = n.split("::", 1)[1]
        temporal = sig.endswith("__temporal")
        base = sig[:-len("__temporal")] if temporal else sig
        feat_cols.append(col_idx[base] + (R_B if temporal else 0))
    power_rtl = np.asarray(X[:, feat_cols].dot(coef)).flatten() + intercept
    t_scope = time.time() - t0

    out = {"bench": args.bench, "rtl_sim_s": t_sim, "feature_extract_s": t_feat,
           "scope_eval_s": t_scope, "rtl_total_s": t_sim + t_feat + t_scope, "n_cycles": int(X.shape[0])}
    out_path = os.path.join(ROOT, f"paper_reproduction/figures/speedup_rtl_{args.bench}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=2)
    print(json.dumps(out, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
