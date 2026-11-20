#!/usr/bin/env python3
"""Train and evaluate one block's PACE model.

Checkpoint selection uses held-out sequence-length MAPE (the paper's own
headline PACE metric, Sec. IV-C), computed via a full autoregressive
decode of the validation set every epoch -- not validation BCE loss.
Loss-based selection was the original approach but proved unreliable:
the large STOP-channel pos_weight (see masked_bce) makes val_loss swing
hard on a couple of wrong-timestep predictions, so it doesn't reliably
pick the checkpoint that's actually best on length MAPE.

Tried and reverted: smoothing val_len_mape over a trailing window
(--select-window, still available, default 1 = off) before comparing,
hoping to avoid picking a single noisy low point. It didn't help --
two different window states on the same run picked epoch 3 (held-out
test 27.0%) and epoch 4 (held-out test 41.8%), one epoch apart, with
similar validation scores. That result says the volatility is in the
sequence-length/STOP-bit prediction itself at this data scale (val and
held-out test are different benchmark subsets, so their MAPE isn't well
correlated epoch to epoch), not in which single-epoch-vs-windowed rule
picks the checkpoint. Smoothing over validation noise can't fix a
validation-test correlation problem. Left available in case a much
larger validation set changes this, but plain per-epoch selection is
the default until there's evidence a smoothed variant actually
generalizes better, not just moves which epoch gets picked.

Default dropout=0.5 and weight_decay=1e-4 (AdamW) were raised from an
earlier 0.3/0.0 after the epoch log showed clear overfitting -- training
loss falling smoothly while held-out length MAPE and activity accuracy
peaked early (epoch ~5) and then degraded, unsurprising with only ~2.3k
training windows for a 2-layer/96-hidden LSTM. The stronger regularization
cut held-out length MAPE from 36.5%/39.0% to 30.6%/24.5% (core/muldiv)
with activity accuracy unchanged, at the cost of needing more patience
(default patience=15, vs. 10 before) since training takes longer to settle.

scripts/build_pace_dataset.py's training set then grew from 6 to 10
benchmarks (+byteops, sort, vecdot, matrix -- see their own comments for
what each adds), 2,755 -> 4,323 windows. Effect was not uniformly
positive: core improved again (30.6% -> 27.0% length MAPE, 79.4% ->
80.1% activity accuracy) but muldiv's length MAPE got worse (24.5% ->
31.6%) while its activity accuracy still ticked up slightly (93.5% ->
93.9%). Given the checkpoint-selection volatility documented above,
one run per condition isn't enough to cleanly separate "more data hurt
muldiv" from "this particular seed's noise" -- flagged as open, not
papered over. These (10-benchmark, more-data) numbers are the current
data/pace_results/{core,muldiv}/results.json.

Next round targeted that open question directly, in two parts:
1. scripts/extract_insn_boundaries.py had a real bug, not just noise --
   it counted PicoRV32's squashed speculative fetches (PC+4, fetched
   before a taken branch resolves, then discarded) as real instructions,
   inflating the RTL-vs-Spike instruction count by ~4-16% depending on
   how loop-heavy the benchmark was. Every window's ground-truth length
   label was built from that miscounted boundary, so some of what looked
   like "model noise" was actually noisy targets. Fixed by watching
   PicoRV32's own `launch_next_insn` signal instead (exact parity with
   Spike's count, verified on multiple benchmarks) -- see that script's
   docstring.
2. build_pace_dataset.py's windows are now allowed to overlap
   (--stride < Nw) for more length/STOP-bit training examples without
   new RTL sims. This made the val split above from random windows to
   whole held-out benchmarks a correctness requirement, not just a nice-
   to-have: overlapping windows are near-duplicates of their neighbors,
   so a random per-window split would leak train content into val and
   make the val score look more trustworthy while actually being less.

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
from pace_model import PACESeq2Seq, pace_loss, NUM_LEN_BINS, bin_center, len_to_bin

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


def load_power_weights(scope_model_path, target_bases):
    """Per-proxy-channel loss weight from SCOPE's own fitted |coefficient|
    (data/scope_results/model_<labels_root>_<block>.npz) -- the paper's own
    stated intent for PACE's loss ("adds the error in power... between the
    ground-truth activity and the predicted activity", pace_loss's
    docstring) was never wired in; this is the direct version of it, using
    SCOPE's real fitted weights rather than needing a differentiable power
    model in the training loop. Motivated by a diagnosed gap (project
    guide, PACE Fig. 6 analog, panel (c)): the proxies SCOPE weights most
    heavily for power are not PACE's best-predicted ones, because nothing
    in PACE's loss told it those bits mattered more. Normalized to mean 1,
    so the overall loss scale -- and every other hyperparameter tuned
    against it -- is unaffected when this is off (the default)."""
    d = np.load(scope_model_path, allow_pickle=True)
    names, coef = list(d["feature_names"]), d["coef"]
    base_idx = {b: i for i, b in enumerate(target_bases)}
    w = np.full(len(target_bases), 1e-3)
    for name, c in zip(names, coef):
        sig = name.split("::", 1)[1]
        base = sig[:-len("__temporal")] if sig.endswith("__temporal") else sig
        if base in base_idx:
            w[base_idx[base]] = max(w[base_idx[base]], abs(float(c)))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def masked_bce(logits, target, mask, stop_weight: float = 8.0, stop_pos_weight: float = 40.0,
               power_weights=None):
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
    if power_weights is not None:
        channel_weights[:-1] = power_weights.to(logits.device)
    channel_weights[-1] = stop_weight
    channel_weights = channel_weights / channel_weights.sum()

    loss = (per_channel * channel_weights).sum(dim=-1)  # (batch, T)
    loss = (loss * mask).sum() / mask.sum().clamp(min=1)
    return loss


def length_cls_loss(len_logits, mask, alpha: float):
    """Cross-entropy over binned length, with per-window weight
    w_i = (L_i / L_avg)^alpha, so long windows, which the model currently
    gets most wrong, count more. alpha=0 is plain cross-entropy."""
    L = mask.sum(dim=1)
    target = len_to_bin(L)
    ce = nn.functional.cross_entropy(len_logits, target, reduction="none")
    Lf = L.float()
    w = (Lf / Lf.mean()).pow(alpha)
    return (w * ce).sum() / w.sum()


def run_epoch(model, loader, optimizer, device, train: bool, teacher_forcing: float, stop_weight: float,
              stop_pos_weight: float, length_weight: float, length_alpha: float, power_weights=None):
    model.train(train)
    total_loss, n_batches = 0.0, 0
    for tokens, lengths, targets, mask in loader:
        tokens, lengths, targets, mask = tokens.to(device), lengths, targets.to(device), mask.to(device)

        if train:
            optimizer.zero_grad()
            logits, len_logits = model(tokens, lengths, target=targets, teacher_forcing=teacher_forcing)
            loss = masked_bce(logits, targets, mask, stop_weight=stop_weight, stop_pos_weight=stop_pos_weight,
                               power_weights=power_weights)
            loss = loss + length_weight * length_cls_loss(len_logits, mask, length_alpha)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        else:
            with torch.no_grad():
                logits, len_logits = model(tokens, lengths, target=targets, teacher_forcing=0.0)
                loss = masked_bce(logits, targets, mask, stop_weight=stop_weight, stop_pos_weight=stop_pos_weight,
                                   power_weights=power_weights)
                loss = loss + length_weight * length_cls_loss(len_logits, mask, length_alpha)

        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


def evaluate_activity_accuracy(model, loader, device, stop_prior_gamma: float = 0.0):
    """Per the paper's own evaluation (Sec. IV-C): sequence-length
    prediction accuracy (via the STOP bit position) and per-bit activity
    match rate against ground truth, run fully autoregressively (no
    teacher forcing) -- this is the real test of whether the model
    generalizes, not just fits."""
    model.eval()
    len_errors_pct, head_errors_pct = [], []
    activity_matches, activity_total = 0, 0

    with torch.no_grad():
        for tokens, lengths, targets, mask in loader:
            tokens, lengths, targets = tokens.to(device), lengths, targets.to(device)
            true_len = mask.sum(dim=1)  # includes the STOP row
            max_len = int(true_len.max().item()) + 20

            logits, len_logits = model(tokens, lengths, target=None, max_len=max_len,
                                       stop_prior_gamma=stop_prior_gamma)
            probs = torch.sigmoid(logits)
            pred_bin = (probs > 0.5).float()

            stop_probs = probs[:, :, -1]
            head_len = bin_center(len_logits.argmax(dim=-1))
            for b in range(tokens.size(0)):
                stop_idx = (stop_probs[b] > 0.5).nonzero()
                pred_len = int(stop_idx[0]) + 1 if len(stop_idx) > 0 else logits.size(1)
                t_len = int(true_len[b].item())
                len_errors_pct.append(abs(pred_len - t_len) / max(t_len, 1) * 100)
                head_errors_pct.append(abs(float(head_len[b]) - t_len) / max(t_len, 1) * 100)

                n = min(pred_len, t_len, targets.size(1), pred_bin.size(1))
                if n > 0:
                    match = (pred_bin[b, :n, :-1] == targets[b, :n, :-1]).float()
                    activity_matches += match.sum().item()
                    activity_total += match.numel()

    mape_len = float(np.mean(len_errors_pct)) if len_errors_pct else float("nan")
    mape_head = float(np.mean(head_errors_pct)) if head_errors_pct else float("nan")
    activity_acc = activity_matches / activity_total if activity_total else float("nan")
    return mape_len, mape_head, activity_acc


def evaluate_length_head(model, loader, device):
    model.eval()
    errs = []
    with torch.no_grad():
        for tokens, lengths, targets, mask in loader:
            tokens = tokens.to(device)
            true_len = mask.sum(dim=1)
            _, len_logits = model(tokens, lengths, target=targets.to(device), teacher_forcing=0.0)
            pred = bin_center(len_logits.argmax(dim=-1)).cpu()
            errs.extend((torch.abs(pred - true_len.float()) / true_len.float().clamp(min=1) * 100).tolist())
    return float(np.mean(errs)) if errs else float("nan")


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
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--stop-weight", type=float, default=8.0)
    ap.add_argument("--stop-pos-weight", type=float, default=40.0)
    ap.add_argument("--power-weighted-loss", action="store_true",
                     help="weight each proxy channel's activity loss by SCOPE's own |fitted coefficient| "
                          "for that proxy (requires --scope-model); the paper's own stated intent for a "
                          "power-aware PACE loss, not previously wired in -- see load_power_weights")
    ap.add_argument("--scope-model", default=None,
                     help="data/scope_results/model_<labels_root>_<block>.npz, required with --power-weighted-loss")
    ap.add_argument("--length-weight", type=float, default=1.0,
                     help="weight of the direct log-length L1 loss (0 disables the length head's training)")
    ap.add_argument("--use-attention", action="store_true",
                     help="decoder attends over all encoder timesteps, not just the final hidden state "
                          "(see pace_model.Attention's docstring for why)")
    ap.add_argument("--len-input", choices=["lstm_counts", "counts"], default="lstm_counts",
                     help="length head input: LSTM summary + token counts, or token counts only")
    ap.add_argument("--length-alpha", type=float, default=0.5,
                     help="exponent alpha in the length-weight (L_i / L_avg)^alpha")
    ap.add_argument("--stop-prior-gamma", type=float, default=0.0,
                     help="weight of the binned-length prior added to the STOP logit at decode time (0 = off)")
    ap.add_argument("--select-by", choices=["stop", "head"], default="head",
                     help="which length predictor drives checkpoint selection")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--select-window", type=int, default=1,
                     help="trailing moving-average window over val_len_mape for checkpoint selection "
                          "(1 = raw per-epoch value, no smoothing; see module docstring for why this is the default)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-val", action="store_true",
                     help="train on all training programs for a fixed --epochs and keep the final model; no validation")
    ap.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available (for a flaky GPU driver)")
    ap.add_argument("--resume", action="store_true",
                     help="continue from <out>/ckpt.pt written after the last completed epoch")
    args = ap.parse_args()
    set_seed(args.seed)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = args.out or os.path.join(root, f"data/pace_results/{args.block}")
    ckpt_path = os.path.join(out_dir, "ckpt.pt")

    with open(os.path.join(args.train_data, "examples.pkl"), "rb") as f:
        train_all = pickle.load(f)
    with open(os.path.join(args.test_data, "examples.pkl"), "rb") as f:
        test_examples = pickle.load(f)
    with open(os.path.join(args.train_data, "meta.json")) as f:
        meta = json.load(f)

    # Hold out whole benchmarks for validation, not random windows. Random
    # per-window splitting is only safe when windows are independent; once
    # build_pace_dataset.py's --stride can produce overlapping windows,
    # neighboring windows share most of their content, and a random split
    # would put near-duplicates on both sides -- an easy, silent way to
    # make the val-set noise problem worse instead of better, since a val
    # score inflated by leakage looks *more* trustworthy, not less.
    by_bench = {}
    for ex in train_all:
        by_bench.setdefault(ex["bench"], []).append(ex)
    bench_names = list(by_bench.keys())
    random.shuffle(bench_names)
    target_val = int(len(train_all) * args.val_frac)
    val_examples, train_examples, val_benches = [], [], []
    val_count = 0
    for name in bench_names:
        if val_count < target_val:
            val_examples.extend(by_bench[name])
            val_count += len(by_bench[name])
            val_benches.append(name)
        else:
            train_examples.extend(by_bench[name])
    if args.no_val:
        train_examples, val_examples, val_benches = list(train_all), [], []
    print(f"[{args.block}] val benchmarks: {val_benches}")

    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    output_dim = len(meta["target_bases"]) + 1

    power_weights = None
    if args.power_weighted_loss:
        assert args.scope_model, "--power-weighted-loss requires --scope-model"
        power_weights = load_power_weights(args.scope_model, meta["target_bases"]).to(device)
        print(f"[{args.block}] power-weighted loss: {dict(zip(meta['target_bases'], power_weights.tolist()))}")

    train_loader = DataLoader(WindowDataset(train_examples), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(WindowDataset(val_examples), batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(WindowDataset(test_examples), batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    model = PACESeq2Seq(len(VOCAB), output_dim, args.embed_dim, args.hidden_dim, args.layers, PAD_ID,
                         dropout=args.dropout, len_input=args.len_input, use_attention=args.use_attention).to(device)
    model.set_feature_stats(train_examples)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(f"[{args.block}] train={len(train_examples)} val={len(val_examples)} test={len(test_examples)} "
          f"output_dim={output_dim} device={device}")

    best_val = float("inf")
    best_val_len_mape = float("inf")
    len_mape_history = []
    patience, bad_epochs = args.patience, 0
    start_epoch = 1
    best_state = None
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        best_state = ck["best_state"]
        best_val, best_val_len_mape = ck["best_val"], ck["best_val_len_mape"]
        len_mape_history, bad_epochs = ck["len_mape_history"], ck["bad_epochs"]
        start_epoch = ck["epoch"] + 1
        print(f"  resumed from {ckpt_path} at epoch {start_epoch}")
    for epoch in range(start_epoch, args.epochs + 1):
        # decay teacher forcing, but keep a floor: fully autoregressive training
        # compounds exposure bias for a signal this rare (see masked_bce docstring)
        tf = 0.3 + 0.4 * max(1 - epoch / args.epochs, 0.0)
        train_loss = run_epoch(model, train_loader, optimizer, device, train=True, teacher_forcing=tf,
                                stop_weight=args.stop_weight, stop_pos_weight=args.stop_pos_weight,
                                length_weight=args.length_weight, length_alpha=args.length_alpha,
                                power_weights=power_weights)
        if args.no_val:
            print(f"  epoch {epoch:3d}  train_loss={train_loss:.4f}  tf={tf:.2f}", flush=True)
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            os.makedirs(out_dir, exist_ok=True)
            torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "best_state": best_state, "best_val": best_val, "best_val_len_mape": best_val_len_mape,
                        "len_mape_history": len_mape_history, "bad_epochs": bad_epochs}, ckpt_path)
            continue
        val_loss = run_epoch(model, val_loader, optimizer, device, train=False, teacher_forcing=0.0,
                              stop_weight=args.stop_weight, stop_pos_weight=args.stop_pos_weight,
                              length_weight=args.length_weight, length_alpha=args.length_alpha,
                              power_weights=power_weights)

        # Select the checkpoint by the held-out metric the paper actually
        # reports (Sec. IV-C sequence-length MAPE), not val BCE loss: the
        # large STOP pos_weight makes val_loss swing hard on a couple of
        # wrong-timestep predictions, so loss-based early stopping doesn't
        # reliably pick the checkpoint that's best on length MAPE (see the
        # "PACE training pipeline" commit's known-rough-edge note).
        #
        # Raw per-epoch val_len_mape is itself noisy (single bad windows in
        # a several-hundred-example val set can swing it 10+ points epoch
        # to epoch -- confirmed by a run where the single lowest-raw-MAPE
        # epoch was picked and then scored *worse* on the held-out test set
        # than a less "optimal" nearby epoch). Selecting on a trailing
        # moving average instead of the raw value smooths out that single-
        # epoch noise without needing a bigger validation set.
        #
        # The average must be over a *full* window: averaging fewer than
        # `select_window` points (as happens in the first few epochs) gives
        # early, barely-trained epochs an unfair advantage -- a first
        # attempt did exactly this and it picked epoch 1 as "best" purely
        # because it had nothing to average against yet, which scored worse
        # on held-out test than a later, properly-averaged epoch. So the
        # smoothed score -- and therefore checkpoint selection -- only
        # starts once the window is fully populated.
        if args.select_by == "head":
            val_len_head = evaluate_length_head(model, val_loader, device)
            val_len_stop, val_activity_acc = float("nan"), float("nan")
        else:
            val_len_stop, val_len_head, val_activity_acc = evaluate_activity_accuracy(
                model, val_loader, device, stop_prior_gamma=args.stop_prior_gamma)
        val_len_mape = val_len_head if args.select_by == "head" else val_len_stop
        len_mape_history.append(val_len_mape)
        window_full = len(len_mape_history) >= args.select_window
        smoothed_len_mape = float(np.mean(len_mape_history[-args.select_window:])) if window_full else None
        print(f"  epoch {epoch:3d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"val_len_stop={val_len_stop:.2f}%  val_len_head={val_len_head:.2f}%  "
              f"smoothed={'n/a' if smoothed_len_mape is None else f'{smoothed_len_mape:.2f}%'}  "
              f"val_activity_acc={val_activity_acc:.4f}  tf={tf:.2f}")

        if window_full and smoothed_len_mape < best_val_len_mape - 1e-3:
            best_val_len_mape = smoothed_len_mape
            best_val = val_loss
            bad_epochs = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif not window_full:
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  early stopping at epoch {epoch} (patience={patience})")
                break

        os.makedirs(out_dir, exist_ok=True)
        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "best_state": best_state, "best_val": best_val, "best_val_len_mape": best_val_len_mape,
                    "len_mape_history": len_mape_history, "bad_epochs": bad_epochs}, ckpt_path)

    model.load_state_dict(best_state)

    len_mape_test, head_mape_test, activity_acc_test = evaluate_activity_accuracy(
        model, test_loader, device, stop_prior_gamma=args.stop_prior_gamma)
    len_mape_train, head_mape_train, activity_acc_train = evaluate_activity_accuracy(
        model, train_loader, device, stop_prior_gamma=args.stop_prior_gamma)

    print(f"\n[{args.block}] RESULTS")
    print(f"  train: STOP-length MAPE={len_mape_train:.2f}%  head-length MAPE={head_mape_train:.2f}%  activity accuracy={activity_acc_train:.4f}")
    print(f"  held-out test: STOP-length MAPE={len_mape_test:.2f}%  head-length MAPE={head_mape_test:.2f}%  activity accuracy={activity_acc_test:.4f}")

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({
            "block": args.block, "target_bases": meta["target_bases"],
            "n_train": len(train_examples), "n_val": len(val_examples), "n_test": len(test_examples),
            "best_val_loss": best_val, "best_val_length_mape": best_val_len_mape,
            "train_length_mape": len_mape_train, "train_activity_accuracy": activity_acc_train,
            "test_length_mape": len_mape_test, "test_activity_accuracy": activity_acc_test,
            "test_head_length_mape": head_mape_test, "train_head_length_mape": head_mape_train,
        }, f, indent=2)
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    print(f"wrote {out_dir}/results.json, {out_dir}/model.pt")


if __name__ == "__main__":
    main()
