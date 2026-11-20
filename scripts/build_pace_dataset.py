#!/usr/bin/env python3
"""Assemble PACE training examples: tokenized Spike transaction windows
paired with their aligned RTL power-proxy activity targets.

For one block, the target signals are the unique base signals among
SCOPE's own_proxies for that block (a "__temporal" proxy collapses to
its base signal -- predicting the raw activity is enough; the temporal
feature SCOPE trained on is a fixed transform of it, not a separate
physical quantity PACE needs to predict twice).

Windowing (paper Sec. III-B.1, Nw=10 transactions/window): transactions
[i*stride, i*stride+Nw) of the Spike trace map to RTL cycles
[fetch_cycle(i*stride), fetch_cycle(i*stride+Nw)) via
scripts/extract_insn_boundaries.py's per-instruction issue-cycle index --
positional correspondence (k-th Spike instruction <-> k-th RTL issued
instruction). This used to carry a small but real drift (RTL count ran a
few percent ahead of Spike's, worst on loop-heavy benchmarks) traced to
extract_insn_boundaries.py counting PicoRV32's squashed speculative
fetches after taken branches as real instructions; fixed there (now
watches `launch_next_insn`, verified exact parity with Spike's count).

--stride (default Nw, i.e. non-overlapping) controls window density.
stride < Nw gives overlapping windows -- more (correlated) examples for
the STOP-bit/sequence-length prediction task without new RTL simulation,
at the cost of adjacent windows sharing most of their content. Because
of that overlap, train/val splitting must never be done per-window (a
val window and a near-duplicate train window would leak) -- see
train_pace.py's val split, which holds out whole benchmarks instead.

Usage:
    python3 scripts/build_pace_dataset.py --benchmarks arith branchy ... \
        --block core --scope-results data/scope_results/pilot_run_labels_liberty.json \
        --out data/pace/core --stride 5
"""
import argparse
import json
import os

import numpy as np
from scipy import sparse

from pace_tokenizer import tokenize_window, encode, TOKEN_TO_ID

NW = 10  # transactions per window, matching the paper's Table III


def load_spike_trace(path):
    words = []
    with open(path) as f:
        for line in f:
            _, word_hex = line.split()
            words.append(int(word_hex, 16))
    return words


def resolve_target_columns(block, scope_results_path, feature_columns):
    with open(scope_results_path) as f:
        r = json.load(f)
    proxy_names = r["results"][block]["own_proxies"]
    bases = sorted({n.split("::", 1)[1].replace("__temporal", "") for n in proxy_names})
    col_index = {c: i for i, c in enumerate(feature_columns)}
    missing = [b for b in bases if b not in col_index]
    if missing:
        raise SystemExit(f"{block}: target signals not found in feature columns: {missing}")
    return bases, [col_index[b] for b in bases]


def build_examples(bench, block, root, target_bases, target_cols, stride):
    spike_words = load_spike_trace(os.path.join(root, f"build/spike/{bench}/spike_trace.txt"))
    fetch_cycles = np.load(os.path.join(root, f"data/features/{bench}/insn_cycles.npy"))
    X = sparse.load_npz(os.path.join(root, f"data/features/{bench}/{block}.npz"))
    R_B = X.shape[1] // 2
    transitions = X[:, :R_B]  # (C, R_B) -- raw per-cycle bit-toggle activity

    n = min(len(spike_words), len(fetch_cycles))
    examples = []

    for start in range(0, n - 1, stride):
        end = min(start + NW, n)
        if end - start < 2:
            break
        window_words = spike_words[start:end]
        c0, c1 = int(fetch_cycles[start]), int(fetch_cycles[end - 1]) + 1
        c1 = min(c1, transitions.shape[0])
        if c1 <= c0:
            continue

        tokens = tokenize_window(window_words)
        token_ids = encode(tokens)

        activity = np.asarray(transitions[c0:c1, target_cols].todense(), dtype=np.float32)
        stop_col = np.zeros((activity.shape[0] + 1, 1), dtype=np.float32)
        stop_col[-1, 0] = 1.0
        activity_padded = np.vstack([activity, np.zeros((1, activity.shape[1]), dtype=np.float32)])
        target = np.hstack([activity_padded, stop_col])  # (Cw+1, M+1)

        examples.append({"token_ids": token_ids, "target": target, "bench": bench,
                          "cycle_range": (c0, c1)})

    return examples


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmarks", nargs="+", required=True)
    ap.add_argument("--block", required=True)
    ap.add_argument("--scope-results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=NW,
                     help="cycle stride between window starts, in transactions; "
                          "default NW (non-overlapping); < NW gives overlapping windows")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, f"data/features/{args.benchmarks[0]}/{args.block}_columns.json")) as f:
        feature_columns = json.load(f)

    target_bases, target_cols = resolve_target_columns(args.block, args.scope_results, feature_columns)
    print(f"[{args.block}] {len(target_bases)} target signals (M={len(target_bases)}, output_dim={len(target_bases)+1})")

    all_examples = []
    for bench in args.benchmarks:
        ex = build_examples(bench, args.block, root, target_bases, target_cols, args.stride)
        print(f"  {bench}: {len(ex)} windows")
        all_examples.extend(ex)

    os.makedirs(args.out, exist_ok=True)
    np.save(os.path.join(args.out, "targets.json.npy"), np.array(target_bases, dtype=object))
    import pickle
    with open(os.path.join(args.out, "examples.pkl"), "wb") as f:
        pickle.dump(all_examples, f)
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump({"block": args.block, "target_bases": target_bases, "nw": NW, "stride": args.stride,
                    "n_examples": len(all_examples), "benchmarks": args.benchmarks}, f, indent=2)

    print(f"wrote {len(all_examples)} total windows -> {args.out}")


if __name__ == "__main__":
    main()
