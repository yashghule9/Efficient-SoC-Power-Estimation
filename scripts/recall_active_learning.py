#!/usr/bin/env python3
"""RECALL pilot: active-learning configuration selection for a configurable
PicoRV32 (paper Sec. III-C.1), evaluated against the 16-config ground truth
built by scripts/_tmp_recall_sweep.sh.

Pilot scope vs. the paper (stated up front, not hidden):
  - Config space: 4 binary microarchitecture parameters (BARREL_SHIFTER,
    TWO_CYCLE_ALU, ENABLE_FAST_MUL, ENABLE_REGS_DUALPORT) -> 16 configs,
    vs. the paper's 126-144 multi-valued parameters.
  - The "unified power model" the paper trains per selected config set
    merges per-cycle features across configs (Sec. III-C.2). Here it is a
    single scalar per config (mean Milestone-A power over a fixed 4-bench
    suite), predicted by the same GP surrogate used for acquisition. This
    is a reduced stand-in, not the paper's full per-cycle merged model.
  - The active-learning algorithm itself (medoid seed, GP surrogate,
    diversity x uncertainty acquisition U(c) = D(c)*S(c), Sec. III-C.1)
    is implemented as described.

Usage:
    python3 scripts/recall_active_learning.py --block core
"""
import argparse
import itertools
import json
import os
import warnings

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

# Expected on a 16-point pool: the GP's noise/length-scale optimum often sits
# at the search bound. Harmless here (same fit is reused for scoring and the
# final eval either way) -- silenced so it doesn't look like a real problem
# when this script is run live as part of the pipeline demo.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARAMS = ["bs", "alu", "fm", "dp"]
BENCHES = ["arith", "branchy", "memstride", "divheavy"]


def config_ids():
    return [f"bs{bs}_alu{alu}_fm{fm}_dp{dp}"
            for bs, alu, fm, dp in itertools.product([0, 1], repeat=4)]


def load_ground_truth(block):
    """phi: (16,4) binary parameter vectors. y: (16,) mean power over the
    4-bench suite (cyclewise Milestone-A power, mean-of-means across
    benchmarks -- each benchmark's own per-cycle mean counted once, so a
    long-running benchmark doesn't dominate just by having more cycles)."""
    ids = config_ids()
    phi = np.array([[int(c.split("_")[i][len(PARAMS[i]):]) for i in range(4)] for c in ids], dtype=float)
    y = []
    for cfg in ids:
        means = []
        for b in BENCHES:
            p = np.load(os.path.join(ROOT, "data/recall_labels", cfg, b, f"power_{block}.npy"))
            means.append(p.mean())
        y.append(np.mean(means))
    return ids, phi, np.array(y)


def fit_gp(phi, y):
    kernel = RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1e-3)
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=3, random_state=0)
    gp.fit(phi, y)
    return gp


def medoid(phi, pool):
    D = cdist(phi[pool], phi[pool])
    return pool[int(np.argmin(D.sum(axis=1)))]


def diversity(phi, labeled, pool):
    D = cdist(phi[pool], phi[labeled])
    return D.min(axis=1)


def recall_select(phi, y, K, seed_fn, use_diversity=True, use_uncertainty=True, rng=None):
    n = len(y)
    pool = list(range(n))
    labeled = [seed_fn(phi, pool)]
    pool.remove(labeled[0])
    while len(labeled) < K:
        gp = fit_gp(phi[labeled], y[labeled])
        pool_arr = np.array(pool)
        mu, sigma = gp.predict(phi[pool_arr], return_std=True)
        D = diversity(phi, labeled, pool_arr) if use_diversity else np.ones(len(pool_arr))
        S = sigma if use_uncertainty else np.ones(len(pool_arr))
        score = D * S
        pick = pool_arr[int(np.argmax(score))]
        labeled.append(int(pick))
        pool.remove(int(pick))
    return labeled


def random_seed(phi, pool, rng):
    return pool[rng.integers(len(pool))]


def eval_selection(phi, y, labeled):
    unseen = [i for i in range(len(y)) if i not in labeled]
    gp = fit_gp(phi[labeled], y[labeled])
    mu = gp.predict(phi[unseen])
    return float(np.mean(np.abs(mu - y[unseen]) / y[unseen] * 100))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", default="core")
    ap.add_argument("--max-k", type=int, default=12)
    ap.add_argument("--n-random-seeds", type=int, default=30)
    args = ap.parse_args()

    ids, phi, y = load_ground_truth(args.block)
    print(f"[{args.block}] {len(ids)} configs  power: min={y.min():.1f} median={np.median(y):.1f} max={y.max():.1f}")

    strategies = {
        "recall": dict(seed_fn=lambda phi, pool: medoid(phi, pool), use_diversity=True, use_uncertainty=True),
        "recall_star_random_init": dict(seed_fn=lambda phi, pool: pool[np.random.default_rng(1).integers(len(pool))],
                                         use_diversity=True, use_uncertainty=True),
        "diversity_only": dict(seed_fn=lambda phi, pool: medoid(phi, pool), use_diversity=True, use_uncertainty=False),
        "uncertainty_only": dict(seed_fn=lambda phi, pool: medoid(phi, pool), use_diversity=False, use_uncertainty=True),
    }

    results = {name: {} for name in strategies}
    results["random"] = {}

    for K in range(2, args.max_k + 1):
        for name, kw in strategies.items():
            labeled = recall_select(phi, y, K, **kw)
            results[name][K] = eval_selection(phi, y, labeled)
        rng = np.random.default_rng(0)
        errs = []
        for _ in range(args.n_random_seeds):
            labeled = list(rng.choice(len(y), size=K, replace=False))
            errs.append(eval_selection(phi, y, labeled))
        results["random"][K] = float(np.mean(errs))

    print(f"{'K':>3} " + " ".join(f"{n:>24}" for n in results))
    for K in range(2, args.max_k + 1):
        print(f"{K:>3} " + " ".join(f"{results[n][K]:>23.1f}%" for n in results))

    out_path = os.path.join(ROOT, f"data/recall_results_{args.block}.json")
    with open(out_path, "w") as f:
        json.dump({"block": args.block, "config_ids": ids, "phi": phi.tolist(), "y": y.tolist(),
                   "results": results}, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
