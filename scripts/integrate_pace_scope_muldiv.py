#!/usr/bin/env python3
"""End-to-end PACE -> SCOPE for `muldiv` -- the harder case `scripts/
integrate_pace_scope.py` explicitly deferred: muldiv's SCOPE power model
needs 6 proxies borrowed from `core` (its own_proxies list has 0 reused,
but muldiv's does), so this combines TWO PACE models' predictions on the
same windows, not one.

Verified precondition: data/pace/{core,muldiv}_test/examples.pkl windows
align 1:1 by index (same bench, same cycle_range for every one of the 632
held-out windows) -- both were built from the same Spike trace with the
same Nw stride, just with different target columns.

Per window, each model predicts its own length; the two can differ. Only
cycles valid under BOTH predictions (and the true window) are compared,
same spirit as the single-model script's n = min(pred_len, true_len).

Usage:
    python3 scripts/integrate_pace_scope_muldiv.py \
        --muldiv-run-dir data/pace_results/muldiv_tok --muldiv-gamma 2 \
        --core-run-dir data/pace_results/core_std --core-gamma 2 \
        --scope-model data/scope_results/model_labels_liberty_muldiv.npz
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pace_tokenizer import VOCAB  # noqa: E402
from pace_model import PACESeq2Seq  # noqa: E402
from train_pace import PAD_ID  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model(run_dir, n_bases, device):
    model = PACESeq2Seq(len(VOCAB), n_bases + 1, 32, 96, 2, PAD_ID, dropout=0.5).to(device)
    state = torch.load(os.path.join(ROOT, run_dir, "model.pt"), map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(k not in ("feat_mean", "feat_std") for k in missing):
        raise SystemExit(f"unexpected state_dict mismatch: missing={missing} unexpected={unexpected}")
    if missing:
        # Pre-standardization checkpoint (e.g. muldiv_tok): feat_mean=0, feat_std=1
        # makes the scaling a no-op, exactly reproducing how it was actually trained.
        print(f"  {run_dir}: no feature-standardization buffers in checkpoint, using identity scaling "
              f"(matches how this model was trained)")
    model.eval()
    return model


def predict(model, ex, device, gamma, max_extra=20):
    true_len = ex["target"].shape[0]
    tokens = torch.tensor(ex["token_ids"], dtype=torch.long, device=device).unsqueeze(0)
    lengths = torch.tensor([len(ex["token_ids"])])
    logits, _ = model(tokens, lengths, target=None, max_len=true_len + max_extra, stop_prior_gamma=gamma)
    probs = torch.sigmoid(logits)[0].detach().cpu().numpy()
    stop_idx = np.nonzero(probs[:, -1] > 0.5)[0]
    pred_len = int(stop_idx[0]) + 1 if len(stop_idx) else probs.shape[0]
    return (probs[:pred_len, :-1] > 0.5).astype(np.float64), pred_len, true_len


def build_plan(feature_names, core_bases, muldiv_bases):
    core_idx = {b: i for i, b in enumerate(core_bases)}
    muldiv_idx = {b: i for i, b in enumerate(muldiv_bases)}
    plan = []
    for name in feature_names:
        prefix, sig = name.split("::", 1)
        temporal = sig.endswith("__temporal")
        base = sig[:-len("__temporal")] if temporal else sig
        if prefix == "muldiv":
            plan.append(("muldiv", muldiv_idx[base], temporal))
        elif prefix == "core":
            plan.append(("core", core_idx[base], temporal))
        else:
            raise SystemExit(f"unexpected feature prefix in '{name}'")
    return plan


def features_from(plan, core_act, muldiv_act, n):
    core_prev = np.vstack([np.zeros((1, core_act.shape[1])), core_act[:-1]])[:n]
    muldiv_prev = np.vstack([np.zeros((1, muldiv_act.shape[1])), muldiv_act[:-1]])[:n]
    out = np.zeros((n, len(plan)))
    for j, (src, idx, temporal) in enumerate(plan):
        act, prev = (core_act, core_prev) if src == "core" else (muldiv_act, muldiv_prev)
        out[:, j] = act[:n, idx] * prev[:, idx] if temporal else act[:n, idx]
    return out


def mape(pred, true):
    return float(np.mean(np.abs(pred - true) / np.maximum(np.abs(true), 1e-6)) * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--muldiv-run-dir", required=True)
    ap.add_argument("--core-run-dir", required=True)
    ap.add_argument("--scope-model", required=True)
    ap.add_argument("--muldiv-gamma", type=float, default=2.0)
    ap.add_argument("--core-gamma", type=float, default=2.0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    core_bases = json.load(open(os.path.join(ROOT, "data/pace/core/meta.json")))["target_bases"]
    muldiv_bases = json.load(open(os.path.join(ROOT, "data/pace/muldiv/meta.json")))["target_bases"]

    d = np.load(os.path.join(ROOT, args.scope_model), allow_pickle=True)
    feature_names, coef, intercept = list(d["feature_names"]), d["coef"].astype(np.float64), float(d["intercept"])
    plan = build_plan(feature_names, core_bases, muldiv_bases)
    n_core_feats = sum(1 for s, _, _ in plan if s == "core")
    print(f"[muldiv] SCOPE model: {len(feature_names)} features ({len(plan) - n_core_feats} from muldiv's own "
          f"PACE model, {n_core_feats} borrowed from core's)")

    core_model = load_model(args.core_run_dir, len(core_bases), device)
    muldiv_model = load_model(args.muldiv_run_dir, len(muldiv_bases), device)

    core_examples = pickle.load(open(os.path.join(ROOT, "data/pace/core_test/examples.pkl"), "rb"))
    muldiv_examples = pickle.load(open(os.path.join(ROOT, "data/pace/muldiv_test/examples.pkl"), "rb"))
    assert len(core_examples) == len(muldiv_examples)
    for a, b in zip(core_examples, muldiv_examples):
        assert a["bench"] == b["bench"] and a["cycle_range"] == b["cycle_range"], \
            "core/muldiv test windows are not aligned -- rebuild both with the same stride"

    true_power = {}

    def power_for(bench):
        if bench not in true_power:
            true_power[bench] = np.load(os.path.join(ROOT, "data/labels_liberty", bench, "power_muldiv.npy"))
        return true_power[bench]

    errs, true_windowed_errs = [], []
    per_bench = {}

    with torch.no_grad():
        for cex, mex in zip(core_examples, muldiv_examples):
            core_act, core_plen, _ = predict(core_model, cex, device, args.core_gamma)
            muldiv_act, muldiv_plen, true_len = predict(muldiv_model, mex, device, args.muldiv_gamma)
            n = min(core_plen, muldiv_plen, true_len)
            if n <= 0:
                continue

            pred_feat = features_from(plan, core_act, muldiv_act, n)
            pred_power = pred_feat.dot(coef) + intercept
            tp = power_for(mex["bench"])[mex["cycle_range"][0]:mex["cycle_range"][0] + n]
            e = mape(pred_power, tp)
            errs.append(e)
            per_bench.setdefault(mex["bench"], []).append(e)

            true_core_act = cex["target"][:n, :-1]
            true_muldiv_act = mex["target"][:n, :-1]
            true_feat = features_from(plan, true_core_act, true_muldiv_act, n)
            true_windowed_errs.append(mape(true_feat.dot(coef) + intercept, tp))

    print(f"\n[muldiv] per-window end-to-end PACE(x2)->SCOPE power MAPE: "
          f"{np.mean(errs):.2f}%  (n={len(errs)} windows)")
    print(f"  sanity baseline (true activity, same windowing): {np.mean(true_windowed_errs):.2f}%")
    for b, e in per_bench.items():
        print(f"  {b}: {np.mean(e):.2f}%  (n={len(e)})")


if __name__ == "__main__":
    main()
