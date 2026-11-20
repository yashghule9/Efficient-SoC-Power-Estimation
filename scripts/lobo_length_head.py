#!/usr/bin/env python3
"""Leave-one-benchmark-out evaluation of window-length predictors.

Pools every window from all 12 microbenchmarks (train + held-out test sets),
holds out one benchmark at a time, and reports length MAPE on the held-out
program. Only the length head is evaluated (no sequence decoding), so this
runs in seconds per fold and gives a per-program spread.

Predictors:
  ridge        RidgeCV on token counts, predicts raw length
  binned_lin   softmax over 32 length bins from token counts, length-weighted CE

Usage:
    python3 scripts/lobo_length_head.py --block core
"""
import argparse
import os
import pickle
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import RidgeCV

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pace_tokenizer import VOCAB  # noqa: E402
from pace_model import NUM_LEN_BINS, LEN_BIN_WIDTH  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_all(block):
    pool = []
    for sub in [block, f"{block}_test"]:
        with open(os.path.join(ROOT, "data/pace", sub, "examples.pkl"), "rb") as f:
            pool.extend(pickle.load(f))
    return pool


def counts(ex):
    M = np.zeros((len(ex), len(VOCAB)), dtype=np.float32)
    for i, e in enumerate(ex):
        for t in e["token_ids"]:
            M[i, t] += 1
    return M


def lengths(ex):
    return np.array([e["target"].shape[0] for e in ex], dtype=np.float64)


def fit_ridge(Xtr, ytr):
    m = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Xtr, ytr)
    return lambda X: m.predict(X)


def fit_binned(Xtr, ytr, epochs=300, alpha=0.5, seed=0):
    torch.manual_seed(seed)
    X = torch.log1p(torch.tensor(Xtr))
    L = torch.tensor(ytr).long()
    bins = (L // LEN_BIN_WIDTH).clamp(max=NUM_LEN_BINS - 1)
    w = (L.float() / L.float().mean()).pow(alpha)
    net = nn.Linear(X.shape[1], NUM_LEN_BINS)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss(reduction="none")
    for _ in range(epochs):
        opt.zero_grad()
        loss = (w * ce(net(X), bins)).sum() / w.sum()
        loss.backward()
        opt.step()

    def predict(Xq):
        with torch.no_grad():
            p = net(torch.log1p(torch.tensor(Xq))).argmax(-1).numpy()
        return p * LEN_BIN_WIDTH + LEN_BIN_WIDTH / 2
    return predict


def mape(pred, true):
    return float(np.mean(np.abs(pred - true) / true * 100))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", required=True)
    ap.add_argument("--cap", type=int, default=0,
                     help="max training windows per program (0 = no cap); held-out program is never capped")
    args = ap.parse_args()

    pool = load_all(args.block)
    names = sorted({e["bench"] for e in pool})
    X_all = counts(pool)
    y_all = lengths(pool)
    bench_all = np.array([e["bench"] for e in pool])

    print(f"[{args.block}] {len(pool)} windows from {len(names)} programs, train cap={args.cap or 'none'}")
    print(f"{'held-out':>12} {'n':>5} {'ridge MAPE':>11} {'binned MAPE':>12}")
    results = {"ridge": [], "binned": []}
    rng = np.random.default_rng(0)
    for b in names:
        tr = bench_all != b
        te = ~tr
        if args.cap:
            keep = np.zeros(len(pool), dtype=bool)
            for other in names:
                if other == b:
                    continue
                idx = np.flatnonzero(bench_all == other)
                if len(idx) > args.cap:
                    idx = rng.choice(idx, size=args.cap, replace=False)
                keep[idx] = True
            tr = keep
        r_pred = fit_ridge(X_all[tr], y_all[tr])(X_all[te])
        b_pred = fit_binned(X_all[tr], y_all[tr])(X_all[te])
        rm = mape(r_pred, y_all[te])
        bm = mape(b_pred, y_all[te])
        results["ridge"].append(rm)
        results["binned"].append(bm)
        print(f"{b:>12} {int(te.sum()):>5} {rm:>10.1f}% {bm:>11.1f}%", flush=True)

    for k, v in results.items():
        print(f"{k:>8}: mean {np.mean(v):.1f}%  std {np.std(v):.1f}%  worst {np.max(v):.1f}%")


if __name__ == "__main__":
    main()
