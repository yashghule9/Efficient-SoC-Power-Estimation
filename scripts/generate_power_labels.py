#!/usr/bin/env python3
"""Milestone-A power label generator.

Not physically grounded (no synthesis, no cell library) -- the point is
to get SCOPE's regression + proxy-selection algorithm working end to end
on *something* before swapping in a physically-grounded model (Yosys +
sky130 liberty capacitances) in Milestone B. See the plan doc.

Ground truth model, per block B and cycle t:

    P_B(t) = leakage_B + sum_i( weight_i * transition_i(t) ) + noise(t)

`weight_i` is a fixed, deterministic per-bit "pretend capacitance",
drawn from a lognormal distribution keyed by the bit's own name (via a
hash) so the same wire gets the same weight every time it appears,
regardless of which benchmark or extraction run produced the feature
file. This is deliberately *not* uniform: a lognormal weight
distribution means a few bits dominate power and most barely matter,
which is exactly the kind of sparse structure SCOPE's proxy selection
is supposed to discover. The weights are saved alongside the labels so
a later step can check whether SCOPE actually recovered the
high-weight bits as proxies.

Usage:
    python scripts/generate_power_labels.py --benchmarks arith branchy ... --blocks core muldiv
"""
import argparse
import hashlib
import json
import os

import numpy as np
from scipy import sparse


def weight_for_column(name, sigma=0.8):
    """Deterministic pretend-capacitance for one named signal bit."""
    h = hashlib.md5(name.encode()).digest()
    seed = int.from_bytes(h[:4], "little")
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, sigma)
    return float(np.exp(z))


def generate_block_labels(feature_dir, block, leakage_frac=0.1, noise_frac=0.02, seed=0):
    X = sparse.load_npz(os.path.join(feature_dir, f"{block}.npz"))
    with open(os.path.join(feature_dir, f"{block}_columns.json")) as f:
        columns = json.load(f)
    R_B = len(columns)
    assert X.shape[1] == 2 * R_B, f"{block}: expected {2*R_B} columns, got {X.shape[1]}"

    weights = np.array([weight_for_column(c) for c in columns])
    transitions = X[:, :R_B]
    activity_power = np.asarray(transitions.dot(weights)).flatten()

    leakage = leakage_frac * R_B * np.median(weights)
    power = leakage + activity_power

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, noise_frac * (power.std() + 1e-9), size=power.shape[0])
    power = np.clip(power + noise, a_min=0.0, a_max=None)

    return power, weights, columns, leakage


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features-root", default="data/features")
    ap.add_argument("--labels-root", default="data/labels")
    ap.add_argument("--benchmarks", nargs="+", required=True)
    ap.add_argument("--blocks", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # Ground-truth weights are saved once per block (not per benchmark) --
    # they represent a fixed property of each wire, independent of workload.
    weights_written = set()

    for bench in args.benchmarks:
        out_dir = os.path.join(args.labels_root, bench)
        os.makedirs(out_dir, exist_ok=True)
        feature_dir = os.path.join(args.features_root, bench)

        for block in args.blocks:
            power, weights, columns, leakage = generate_block_labels(
                feature_dir, block, seed=args.seed
            )
            np.save(os.path.join(out_dir, f"power_{block}.npy"), power)

            if block not in weights_written:
                weights_root = os.path.join(args.labels_root, "_weights")
                os.makedirs(weights_root, exist_ok=True)
                with open(os.path.join(weights_root, f"{block}_weights.json"), "w") as f:
                    json.dump(
                        {"columns": columns, "weights": weights.tolist(), "leakage": leakage},
                        f, indent=2,
                    )
                weights_written.add(block)

            print(f"[{bench}/{block}] C={power.shape[0]} power: "
                  f"min={power.min():.2f} median={np.median(power):.2f} "
                  f"max={power.max():.2f} leakage={leakage:.2f}")


if __name__ == "__main__":
    main()
