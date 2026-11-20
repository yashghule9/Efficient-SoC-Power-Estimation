#!/usr/bin/env python3
"""SCOPE Algorithm 1: correlation-ordered, proxy-sharing MCP regression.

Concatenates all requested microbenchmarks into one per-block dataset
(matching the paper: "the RTL simulation of these microbenchmarks" forms
one combined training set), computes the block-level power correlation
matrix, visits blocks in decreasing order of total correlation magnitude,
and for each block trains an MCP-penalized linear regression on [its own
features | proxies already selected for earlier blocks] -- so proxies
naturally get shared across correlated blocks.

Usage:
    python scripts/run_scope.py --benchmarks arith branchy memstride callheavy bitops smoke \
        --blocks-config config/blocks.json --features-root data/features --labels-root data/labels
"""
import argparse
import json
import os

import numpy as np
from scipy import sparse
from skglm.datafits import Quadratic
from skglm.estimators import GeneralizedLinearEstimator
from skglm.penalties import MCPenalty
from skglm.solvers import AndersonCD


def load_block_dataset(features_root, labels_root, benchmarks, block):
    """Vertically stack every benchmark's feature matrix and power-label
    vector for one block, in the given benchmark order (so rows stay
    cycle-aligned across blocks of the *same* benchmark)."""
    X_parts, y_parts, bench_bounds = [], [], []
    cursor = 0
    columns = None
    for bench in benchmarks:
        fdir = os.path.join(features_root, bench)
        X = sparse.load_npz(os.path.join(fdir, f"{block}.npz"))
        with open(os.path.join(fdir, f"{block}_columns.json")) as f:
            cols = json.load(f)
        if columns is None:
            columns = cols
        elif columns != cols:
            raise ValueError(f"{block}: column order differs between benchmarks ({bench})")

        y = np.load(os.path.join(labels_root, bench, f"power_{block}.npy"))
        assert X.shape[0] == y.shape[0]

        X_parts.append(X)
        y_parts.append(y)
        bench_bounds.append((bench, cursor, cursor + X.shape[0]))
        cursor += X.shape[0]

    return sparse.vstack(X_parts, format="csr"), np.concatenate(y_parts), columns, bench_bounds


def fit_mcp(X, y, target_lo=8, target_hi=64, gamma=3.0, max_tries=14):
    """Geometric search over alpha to land the active-feature count in a
    target range -- a stand-in for the paper's validation-set grid search
    over (lambda, gamma), which needs held-out data we don't have yet."""
    alpha_max = np.abs(X.T.dot(y - y.mean())).max() / X.shape[0]
    alpha = alpha_max * 0.5
    best = None

    for _ in range(max_tries):
        penalty = MCPenalty(alpha=alpha, gamma=gamma)
        est = GeneralizedLinearEstimator(
            datafit=Quadratic(), penalty=penalty,
            solver=AndersonCD(tol=1e-4, max_iter=100, fit_intercept=True),
        )
        est.fit(X, y)
        nnz = int(np.count_nonzero(est.coef_))

        if best is None or abs(nnz - (target_lo + target_hi) / 2) < abs(best[1] - (target_lo + target_hi) / 2):
            best = (est, nnz, alpha)

        if target_lo <= nnz <= target_hi:
            return est, nnz, alpha
        alpha = alpha * 0.6 if nnz < target_lo else alpha * 1.6

    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmarks", nargs="+", required=True, help="training benchmarks")
    ap.add_argument("--test-benchmarks", nargs="+", default=[],
                     help="held-out benchmarks, never seen during training -- evaluated only, "
                          "to check the fitted model actually generalizes")
    ap.add_argument("--blocks-config", default="config/blocks.json")
    ap.add_argument("--features-root", default="data/features")
    ap.add_argument("--labels-root", default="data/labels")
    ap.add_argument("--order-override", nargs="+", default=None,
                     help="force the block training order (ablation; must list exactly the configured blocks)")
    ap.add_argument("--out-suffix", default="",
                     help="suffix for the output filename, so an ablation run doesn't overwrite the main result")
    args = ap.parse_args()

    overlap = set(args.benchmarks) & set(args.test_benchmarks)
    if overlap:
        raise SystemExit(f"benchmarks appear in both train and test sets: {overlap}")

    with open(args.blocks_config) as f:
        block_names = list(json.load(f)["blocks"].keys())

    # ---- load every block's combined train (and, if given, test) dataset ----
    data = {}
    test_data = {}
    for block in block_names:
        X, y, columns, bounds = load_block_dataset(
            args.features_root, args.labels_root, args.benchmarks, block
        )
        data[block] = {"X": X, "y": y, "columns": columns, "bounds": bounds}
        print(f"[{block}] train dataset: X={X.shape}, C={y.shape[0]} cycles "
              f"across {len(bounds)} benchmarks")

        if args.test_benchmarks:
            Xt, yt, colst, boundst = load_block_dataset(
                args.features_root, args.labels_root, args.test_benchmarks, block
            )
            assert colst == columns, f"{block}: test columns differ from train columns"
            test_data[block] = {"X": Xt, "y": yt, "bounds": boundst}
            print(f"[{block}]  held-out test: X={Xt.shape}, C={yt.shape[0]} cycles "
                  f"across {len(boundst)} benchmarks (not used in training)")

    # ---- block-level power correlation matrix ----
    power_matrix = np.stack([data[b]["y"] for b in block_names], axis=1)  # requires equal C; see note below
    print("\nblock power correlation matrix:")
    corr = np.corrcoef(power_matrix, rowvar=False)
    for i, bi in enumerate(block_names):
        print(" ", bi, " ".join(f"{corr[i, j]:+.3f}" for j in range(len(block_names))))
    corr_sum = np.abs(corr).sum(axis=1) - 1.0  # exclude self-correlation
    order = [block_names[i] for i in np.argsort(-corr_sum)]
    if args.order_override:
        assert sorted(args.order_override) == sorted(block_names), \
            f"--order-override must list exactly the blocks {block_names}"
        order = args.order_override
        print(f"\ntraining order OVERRIDDEN (ablation, not correlation-chosen): {order}")
    else:
        print(f"\ntraining order (decreasing correlation magnitude): {order}")

    def fit_metrics(coef, intercept, X_aug, y):
        pred = X_aug.dot(coef) + intercept
        resid = y - pred
        mape = np.mean(np.abs(resid) / np.maximum(np.abs(y), 1e-6)) * 100
        r2 = 1 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2)
        return r2, mape

    # ---- Algorithm 1: sequential MCP regression with proxy sharing ----
    shared_proxies = {}        # column name -> train feature vector
    shared_proxies_test = {}   # column name -> held-out test feature vector
    results = {}

    for block in order:
        X, y, columns = data[block]["X"], data[block]["y"], data[block]["columns"]
        # X has 2*len(columns) columns: bit transitions, then the same
        # bits' "transition AND'd with previous cycle" temporal features.
        own_names = [f"{block}::{c}" for c in columns] + [f"{block}::{c}__temporal" for c in columns]

        if shared_proxies:
            extra_cols = list(shared_proxies.keys())
            X_extra = sparse.hstack([shared_proxies[c] for c in extra_cols], format="csr")
            X_aug = sparse.hstack([X, X_extra], format="csr")
            all_names = own_names + extra_cols
        else:
            X_aug = X
            all_names = own_names

        est, nnz, alpha = fit_mcp(X_aug, y)
        coef = est.coef_
        selected_idx = np.nonzero(coef)[0]
        selected_names = [all_names[i] for i in selected_idx]
        own_selected = [n for n in selected_names if n.startswith(f"{block}::")]
        shared_selected = [n for n in selected_names if not n.startswith(f"{block}::")]

        r2, mape = fit_metrics(coef, est.intercept_, X_aug, y)

        print(f"\n[{block}] alpha={alpha:.4g}  proxies selected={nnz} "
              f"(own={len(own_selected)}, reused-from-other-blocks={len(shared_selected)})")
        print(f"  train-set fit: R^2={r2:.4f}  MAPE={mape:.2f}%")
        if shared_selected:
            print(f"  reused proxies: {shared_selected}")

        test_r2 = test_mape = None
        if block in test_data:
            Xt = test_data[block]["X"]
            yt = test_data[block]["y"]
            if shared_proxies_test:
                Xt_extra = sparse.hstack([shared_proxies_test[c] for c in extra_cols], format="csr") if shared_proxies else None
                Xt_aug = sparse.hstack([Xt, Xt_extra], format="csr") if Xt_extra is not None else Xt
            else:
                Xt_aug = Xt
            test_r2, test_mape = fit_metrics(coef, est.intercept_, Xt_aug, yt)
            print(f"  HELD-OUT test fit: R^2={test_r2:.4f}  MAPE={test_mape:.2f}%  "
                  f"(benchmarks: {args.test_benchmarks}, never used in training)")

        # make this block's own selected columns available to later blocks
        for name in own_selected:
            local_col = own_names.index(name)
            shared_proxies[name] = X[:, local_col]
            if block in test_data:
                shared_proxies_test[name] = test_data[block]["X"][:, local_col]

        results[block] = {
            "alpha": alpha, "n_proxies": nnz,
            "own_proxies": own_selected, "reused_proxies": shared_selected,
            "train_r2": r2, "train_mape": mape,
            "test_r2": test_r2, "test_mape": test_mape,
        }

        # Persist the fitted model itself (coefficients + intercept +
        # selected feature names, in matching order) -- the results JSON
        # only ever saved proxy names and accuracy metrics, not something
        # that can be applied to new activity data (e.g. PACE's predicted
        # activity, for an end-to-end PACE->SCOPE inference check).
        model_dir = "data/scope_results"
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f"model_{os.path.basename(args.labels_root)}{args.out_suffix}_{block}.npz")
        np.savez(model_path, feature_names=np.array(selected_names, dtype=object),
                 coef=coef[selected_idx], intercept=est.intercept_)
        print(f"  wrote {model_path}")

    os.makedirs("data/scope_results", exist_ok=True)
    out_path = f"data/scope_results/pilot_run_{os.path.basename(args.labels_root)}{args.out_suffix}.json"
    with open(out_path, "w") as f:
        json.dump({
            "labels_root": args.labels_root,
            "train_benchmarks": args.benchmarks,
            "test_benchmarks": args.test_benchmarks,
            "training_order": order,
            "results": results,
        }, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
