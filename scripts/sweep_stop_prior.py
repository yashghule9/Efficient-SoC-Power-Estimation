#!/usr/bin/env python3
"""Sweep the decode-time STOP prior (gamma) on a trained PACE model.

Eval only: loads a saved model and reports STOP-decode length MAPE and
activity accuracy for each gamma on the validation split (same benchmark-level
split train_pace.py uses for the same seed) and on the held-out test split.

Usage:
    python3 scripts/sweep_stop_prior.py --block core \
        --run-dir data/pace_results/core_cls --gammas 0 0.25 0.5 1.0
"""
import argparse
import json
import os
import pickle
import random
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pace_tokenizer import VOCAB  # noqa: E402
from pace_model import PACESeq2Seq  # noqa: E402
from train_pace import PAD_ID, WindowDataset, collate, evaluate_activity_accuracy  # noqa: E402


def benchmark_split(examples, val_frac, seed):
    """Same benchmark-level split as train_pace.py main()."""
    random.seed(seed)
    by_bench = {}
    for ex in examples:
        by_bench.setdefault(ex["bench"], []).append(ex)
    names = list(by_bench.keys())
    random.shuffle(names)
    target = int(len(examples) * val_frac)
    val, train, val_names = [], [], []
    count = 0
    for name in names:
        if count < target:
            val.extend(by_bench[name])
            count += len(by_bench[name])
            val_names.append(name)
        else:
            train.extend(by_bench[name])
    return train, val, val_names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", required=True)
    ap.add_argument("--train-data", default=None)
    ap.add_argument("--test-data", default=None)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0])
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden-dim", type=int, default=96)
    ap.add_argument("--embed-dim", type=int, default=32)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--len-input", choices=["lstm_counts", "counts"], default="lstm_counts")
    ap.add_argument("--use-attention", action="store_true")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_dir = args.train_data or os.path.join(root, "data/pace", args.block)
    test_dir = args.test_data or os.path.join(root, "data/pace", f"{args.block}_test")

    with open(os.path.join(train_dir, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(train_dir, "examples.pkl"), "rb") as f:
        all_train = pickle.load(f)
    with open(os.path.join(test_dir, "examples.pkl"), "rb") as f:
        test_examples = pickle.load(f)
    _, val_examples, val_names = benchmark_split(all_train, args.val_frac, args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PACESeq2Seq(len(VOCAB), len(meta["target_bases"]) + 1, args.embed_dim, args.hidden_dim,
                        args.layers, PAD_ID, dropout=0.5, len_input=args.len_input,
                        use_attention=args.use_attention).to(device)
    state = torch.load(os.path.join(args.run_dir, "model.pt"), map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(k not in ("feat_mean", "feat_std") for k in missing):
        raise SystemExit(f"unexpected state_dict mismatch: missing={missing} unexpected={unexpected}")
    if missing:
        # Pre-standardization checkpoint (e.g. muldiv_tok): identity scaling,
        # exactly matching how it was actually trained -- not a workaround.
        print(f"  [{args.run_dir}: no standardization buffers in checkpoint, using identity scaling]")

    val_loader = DataLoader(WindowDataset(val_examples), batch_size=32, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(WindowDataset(test_examples), batch_size=32, shuffle=False, collate_fn=collate)

    print(f"[{args.block}] val benchmarks: {val_names}  ({len(val_examples)} windows)")
    print(f"{'gamma':>6}  {'val STOP MAPE':>14}  {'val act acc':>12}  {'test STOP MAPE':>15}  {'test act acc':>13}")
    for g in args.gammas:
        v_mape, _, v_acc = evaluate_activity_accuracy(model, val_loader, device, stop_prior_gamma=g)
        t_mape, _, t_acc = evaluate_activity_accuracy(model, test_loader, device, stop_prior_gamma=g)
        print(f"{g:>6.2f}  {v_mape:>13.2f}%  {v_acc:>12.4f}  {t_mape:>14.2f}%  {t_acc:>13.4f}", flush=True)


if __name__ == "__main__":
    main()
