#!/usr/bin/env python3
"""Train and evaluate one block's PACE model.

Usage:
    python3 scripts/train_pace.py --block core \
        --train-data data/pace/core --test-data data/pace/core_test \
        --epochs 40
"""
import argparse
import json
import os
import pickle
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from pace_tokenizer import VOCAB, TOKEN_TO_ID
from pace_model import PACESeq2Seq, pace_loss

PAD_ID = TOKEN_TO_ID["<PAD>"]


class WindowDataset(Dataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        e = self.examples[idx]
        return torch.tensor(e["token_ids"], dtype=torch.long), torch.tensor(e["target"], dtype=torch.float32)


def collate(batch):
    tokens, targets = zip(*batch)
    lengths = torch.tensor([len(t) for t in tokens])
    max_tok_len = int(lengths.max())
    max_tgt_len = max(t.size(0) for t in targets)
    output_dim = targets[0].size(1)

    tok_padded = torch.full((len(batch), max_tok_len), PAD_ID, dtype=torch.long)
    tgt_padded = torch.zeros(len(batch), max_tgt_len, output_dim, dtype=torch.float32)
    tgt_mask = torch.zeros(len(batch), max_tgt_len, dtype=torch.bool)

    for i, (tok, tgt) in enumerate(zip(tokens, targets)):
        tok_padded[i, :len(tok)] = tok
        tgt_padded[i, :tgt.size(0)] = tgt
        tgt_mask[i, :tgt.size(0)] = True

    return tok_padded, lengths, tgt_padded, tgt_mask


def masked_bce(logits, target, mask, stop_weight: float = 8.0, stop_pos_weight: float = 40.0):
    """BCE per output channel, with two separate fixes for the STOP
    channel (last column), which turned out to have two stacked
    imbalance problems, not one:

    1. Cross-channel: STOP is 1 on exactly one row per window vs. the
       ~33% positive rate of the actual proxy channels -- `stop_weight`
       up-weights the whole channel's contribution to the loss.
    2. Within-channel: even isolated to its own channel, STOP is 0 on
       ~69 of ~70 timesteps in a typical window and 1 on exactly one --
       an unweighted BCE average over time lets the model minimize loss
       by predicting "never stop" and eating one bad timestep, which is
       exactly the failure mode a first fix (cross-channel weighting
       alone) still produced: sequence-length MAPE stayed >60% and the
       autoregressive STOP probability never rose above ~0.15 even after
       full training. `stop_pos_weight` uses BCE's own pos_weight
       argument so the single true-positive timestep counts as much as
       the pos_weight worth of negatives it's outnumbered by.
    """
    pos_weight = torch.ones(logits.size(-1), device=logits.device)
    pos_weight[-1] = stop_pos_weight
    per_channel = nn.functional.binary_cross_entropy_with_logits(
        logits, target, reduction="none", pos_weight=pos_weight
    )
    n_channels = per_channel.size(-1)
    channel_weights = torch.ones(n_channels, device=logits.device)
    channel_weights[-1] = stop_weight
    channel_weights = channel_weights / channel_weights.sum()

    loss = (per_channel * channel_weights).sum(dim=-1)  # (batch, T)
    loss = (loss * mask).sum() / mask.sum().clamp(min=1)
    return loss


def run_epoch(model, loader, optimizer, device, train: bool, teacher_forcing: float, stop_weight: float,
              stop_pos_weight: float):
    model.train(train)
    total_loss, n_batches = 0.0, 0
    for tokens, lengths, targets, mask in loader:
        tokens, lengths, targets, mask = tokens.to(device), lengths, targets.to(device), mask.to(device)
        T = targets.size(1)

        if train:
            optimizer.zero_grad()
            logits = model(tokens, lengths, target=targets, teacher_forcing=teacher_forcing)
            loss = masked_bce(logits, targets, mask, stop_weight=stop_weight, stop_pos_weight=stop_pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        else:
            with torch.no_grad():
                logits = model(tokens, lengths, target=targets, teacher_forcing=0.0)
                loss = masked_bce(logits, targets, mask, stop_weight=stop_weight, stop_pos_weight=stop_pos_weight)

        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


def evaluate_activity_accuracy(model, loader, device):
    """Per the paper's own evaluation (Sec. IV-C): sequence-length
    prediction accuracy (via the STOP bit position) and per-bit activity
    match rate against ground truth, run fully autoregressively (no
    teacher forcing) -- this is the real test of whether the model
    generalizes, not just fits."""
    model.eval()
    len_errors_pct = []
    activity_matches, activity_total = 0, 0

    with torch.no_grad():
        for tokens, lengths, targets, mask in loader:
            tokens, lengths, targets = tokens.to(device), lengths, targets.to(device)
            true_len = mask.sum(dim=1)  # includes the STOP row
            max_len = int(true_len.max().item()) + 20

            logits = model(tokens, lengths, target=None, max_len=max_len)
            probs = torch.sigmoid(logits)
            pred_bin = (probs > 0.5).float()

            stop_probs = probs[:, :, -1]
            for b in range(tokens.size(0)):
                stop_idx = (stop_probs[b] > 0.5).nonzero()
                pred_len = int(stop_idx[0]) + 1 if len(stop_idx) > 0 else logits.size(1)
                t_len = int(true_len[b].item())
                len_errors_pct.append(abs(pred_len - t_len) / max(t_len, 1) * 100)

                n = min(pred_len, t_len, targets.size(1), pred_bin.size(1))
                if n > 0:
                    match = (pred_bin[b, :n, :-1] == targets[b, :n, :-1]).float()
                    activity_matches += match.sum().item()
                    activity_total += match.numel()

    mape_len = float(np.mean(len_errors_pct)) if len_errors_pct else float("nan")
    activity_acc = activity_matches / activity_total if activity_total else float("nan")
    return mape_len, activity_acc


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", required=True)
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--test-data", required=True)
    ap.add_argument("--embed-dim", type=int, default=32)
    ap.add_argument("--hidden-dim", type=int, default=96)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--stop-weight", type=float, default=8.0)
    ap.add_argument("--stop-pos-weight", type=float, default=40.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    set_seed(args.seed)

    with open(os.path.join(args.train_data, "examples.pkl"), "rb") as f:
        train_all = pickle.load(f)
    with open(os.path.join(args.test_data, "examples.pkl"), "rb") as f:
        test_examples = pickle.load(f)
    with open(os.path.join(args.train_data, "meta.json")) as f:
        meta = json.load(f)

    random.shuffle(train_all)
    n_val = int(len(train_all) * args.val_frac)
    val_examples, train_examples = train_all[:n_val], train_all[n_val:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dim = len(meta["target_bases"]) + 1

    train_loader = DataLoader(WindowDataset(train_examples), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(WindowDataset(val_examples), batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(WindowDataset(test_examples), batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    model = PACESeq2Seq(len(VOCAB), output_dim, args.embed_dim, args.hidden_dim, args.layers, PAD_ID,
                         dropout=args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"[{args.block}] train={len(train_examples)} val={len(val_examples)} test={len(test_examples)} "
          f"output_dim={output_dim} device={device}")

    best_val = float("inf")
    patience, bad_epochs = 10, 0
    for epoch in range(1, args.epochs + 1):
        # decay teacher forcing, but keep a floor: fully autoregressive training
        # compounds exposure bias for a signal this rare (see masked_bce docstring)
        tf = 0.3 + 0.4 * max(1 - epoch / args.epochs, 0.0)
        train_loss = run_epoch(model, train_loader, optimizer, device, train=True, teacher_forcing=tf,
                                stop_weight=args.stop_weight, stop_pos_weight=args.stop_pos_weight)
        val_loss = run_epoch(model, val_loader, optimizer, device, train=False, teacher_forcing=0.0,
                              stop_weight=args.stop_weight, stop_pos_weight=args.stop_pos_weight)
        print(f"  epoch {epoch:3d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  tf={tf:.2f}")

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            bad_epochs = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  early stopping at epoch {epoch} (patience={patience})")
                break

    model.load_state_dict(best_state)

    len_mape_test, activity_acc_test = evaluate_activity_accuracy(model, test_loader, device)
    len_mape_train, activity_acc_train = evaluate_activity_accuracy(model, train_loader, device)

    print(f"\n[{args.block}] RESULTS")
    print(f"  train: sequence-length MAPE={len_mape_train:.2f}%  activity accuracy={activity_acc_train:.4f}")
    print(f"  held-out test: sequence-length MAPE={len_mape_test:.2f}%  activity accuracy={activity_acc_test:.4f}")

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = args.out or os.path.join(root, f"data/pace_results/{args.block}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({
            "block": args.block, "target_bases": meta["target_bases"],
            "n_train": len(train_examples), "n_val": len(val_examples), "n_test": len(test_examples),
            "best_val_loss": best_val,
            "train_length_mape": len_mape_train, "train_activity_accuracy": activity_acc_train,
            "test_length_mape": len_mape_test, "test_activity_accuracy": activity_acc_test,
        }, f, indent=2)
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    print(f"wrote {out_dir}/results.json, {out_dir}/model.pt")


if __name__ == "__main__":
    main()
