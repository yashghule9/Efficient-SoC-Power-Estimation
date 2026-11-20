#!/usr/bin/env python3
"""End-to-end PACE -> SCOPE inference check: the paper's actual headline
claim (Fig. 1a/7) is that PACE's predicted activity, fed into SCOPE's
power model, replaces RTL simulation without giving up much accuracy.
Every number reported so far (PACE's own length/activity metrics, SCOPE's
own held-out power MAPE) measured each piece in isolation. This script
chains them: PACE predicts an activity trace from the instruction trace
alone (no RTL), SCOPE's fitted power model (scripts/run_scope.py's
persisted coef/intercept) converts it to a power trace, and that is
compared against the true power trace (from the real RTL activity).

Block scope: `core` only. Its SCOPE power model needs 0 proxies from
other blocks, so one PACE model (predicting core's own 8 base signals)
covers everything the power model needs. `muldiv`'s power model needs 6
proxies borrowed from `core` -- combining two PACE models' outputs is a
separate next step, not done here.

Evaluation is per-window, matched to the window's true cycle range (the
same convention PACE's own held-out metrics already use: n =
min(predicted_length, true_length)) -- not stitched across windows.
Stitching accumulates PACE's ~15-20% per-window length error across tens
of windows and would mostly measure that drift, not the power model's
quality; see --stitch for that number separately, reported honestly as
a deployment-limits finding rather than hidden.

Usage:
    python3 scripts/integrate_pace_scope.py --block core --run-dir data/pace_results/core_std \
        --scope-model data/scope_results/model_labels_liberty_core.npz --stop-prior-gamma 2
"""
import argparse
import json
import os
import pickle

import numpy as np
import torch
from scipy import sparse

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pace_tokenizer import VOCAB  # noqa: E402
from pace_model import PACESeq2Seq  # noqa: E402
from train_pace import PAD_ID  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_scope_model(path):
    d = np.load(path, allow_pickle=True)
    return list(d["feature_names"]), d["coef"].astype(np.float64), float(d["intercept"])


def build_feature_plan(feature_names, target_bases, block_prefix):
    """For each SCOPE feature name (e.g. 'core::top.cpu.mem_xfer' or
    'core::top.cpu.count_cycle[0]__temporal'), resolve which PACE output
    channel it reads from, and whether it's the raw signal or the
    temporal (AND-with-previous-cycle) transform of it."""
    base_idx = {b: i for i, b in enumerate(target_bases)}
    plan = []
    for name in feature_names:
        assert name.startswith(block_prefix + "::")
        sig = name[len(block_prefix) + 2:]
        temporal = sig.endswith("__temporal")
        base = sig[:-len("__temporal")] if temporal else sig
        if base not in base_idx:
            raise SystemExit(f"SCOPE feature base '{base}' not among PACE's target_bases {target_bases}")
        plan.append((base_idx[base], temporal))
    return plan


def activity_to_scope_features(activity, plan):
    """activity: (T, n_bases) binary. Returns (T, len(plan)) feature matrix
    matching SCOPE's [feature_names] order. Row 0's temporal features use
    an all-zero 'previous cycle' (the window's true predecessor cycle is
    not part of this window's prediction)."""
    T = activity.shape[0]
    prev = np.vstack([np.zeros((1, activity.shape[1])), activity[:-1]])
    out = np.zeros((T, len(plan)))
    for j, (bidx, temporal) in enumerate(plan):
        out[:, j] = activity[:, bidx] * prev[:, bidx] if temporal else activity[:, bidx]
    return out


def mape(pred, true):
    return float(np.mean(np.abs(pred - true) / np.maximum(np.abs(true), 1e-6)) * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", default="core")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--scope-model", required=True)
    ap.add_argument("--stop-prior-gamma", type=float, default=2.0)
    ap.add_argument("--len-input", choices=["lstm_counts", "counts"], default="lstm_counts")
    ap.add_argument("--hidden-dim", type=int, default=96)
    ap.add_argument("--embed-dim", type=int, default=32)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--stitch", action="store_true",
                     help="also report the naive whole-program stitched comparison (expect drift)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.load(open(os.path.join(ROOT, "data/pace", args.block, "meta.json")))
    target_bases = meta["target_bases"]
    feature_names, coef, intercept = load_scope_model(os.path.join(ROOT, args.scope_model))
    plan = build_feature_plan(feature_names, target_bases, args.block)
    print(f"[{args.block}] SCOPE model: {len(feature_names)} features, all resolved against "
          f"PACE's {len(target_bases)} predicted base signals")

    model = PACESeq2Seq(len(VOCAB), len(target_bases) + 1, args.embed_dim, args.hidden_dim,
                        args.layers, PAD_ID, dropout=0.5, len_input=args.len_input).to(device)
    model.load_state_dict(torch.load(os.path.join(ROOT, args.run_dir, "model.pt"), map_location=device))
    model.eval()

    examples = pickle.load(open(os.path.join(ROOT, "data/pace", f"{args.block}_test", "examples.pkl"), "rb"))

    true_power_cache = {}

    def true_power_for(bench):
        if bench not in true_power_cache:
            true_power_cache[bench] = np.load(
                os.path.join(ROOT, "data/labels_liberty", bench, f"power_{args.block}.npy"))
        return true_power_cache[bench]

    window_errs = []
    true_windowed_errs = []  # sanity baseline: true activity, same windowing/truncation
    per_bench = {}
    stitched = {} if args.stitch else None

    with torch.no_grad():
        for ex in examples:
            bench = ex["bench"]
            c0, c1 = ex["cycle_range"]
            true_len = c1 - c0
            tokens = torch.tensor(ex["token_ids"], dtype=torch.long, device=device).unsqueeze(0)
            lengths = torch.tensor([len(ex["token_ids"])])
            max_len = true_len + 20
            logits, _ = model(tokens, lengths, target=None, max_len=max_len,
                               stop_prior_gamma=args.stop_prior_gamma)
            probs = torch.sigmoid(logits)[0].cpu().numpy()
            stop_idx = np.nonzero(probs[:, -1] > 0.5)[0]
            pred_len = int(stop_idx[0]) + 1 if len(stop_idx) else probs.shape[0]
            pred_activity = (probs[:pred_len, :-1] > 0.5).astype(np.float64)

            n = min(pred_len, true_len)
            tp = true_power_for(bench)[c0:c0 + n]

            pred_feat = activity_to_scope_features(pred_activity[:n], plan)
            pred_power = pred_feat.dot(coef) + intercept
            e = mape(pred_power, tp)
            window_errs.append(e)
            per_bench.setdefault(bench, []).append(e)

            true_activity = ex["target"][:n, :-1]
            true_feat = activity_to_scope_features(true_activity, plan)
            true_power_windowed = true_feat.dot(coef) + intercept
            true_windowed_errs.append(mape(true_power_windowed, tp))

            if args.stitch:
                d = stitched.setdefault(bench, {"pred": [], "true": []})
                d["pred"].append(pred_feat.dot(coef) + intercept)
                d["true"].append(true_power_for(bench)[c0:c1])

    print(f"\n[{args.block}] per-window end-to-end PACE->SCOPE power MAPE: "
          f"{np.mean(window_errs):.2f}%  (n={len(window_errs)} windows)")
    print(f"  sanity baseline (true activity, same windowing): {np.mean(true_windowed_errs):.2f}%")
    for b, errs in per_bench.items():
        print(f"  {b}: {np.mean(errs):.2f}%  (n={len(errs)})")

    if args.stitch:
        print("\n[stitched, whole-program, naive concatenation]")
        for b, d in stitched.items():
            pred = np.concatenate(d["pred"])
            true = np.concatenate(d["true"])
            n = min(len(pred), len(true))
            print(f"  {b}: stitched MAPE over first {n} cycles = {mape(pred[:n], true[:n]):.2f}%  "
                  f"(predicted length {len(pred)} vs true {len(true)}, "
                  f"drift {100*(len(pred)-len(true))/len(true):+.1f}%)")


if __name__ == "__main__":
    main()
