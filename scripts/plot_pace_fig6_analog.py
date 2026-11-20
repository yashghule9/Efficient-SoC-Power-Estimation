#!/usr/bin/env python3
"""Our own version of the paper's Fig. 6 (PACE qualitative results), built
from real held-out predictions, not copied from the paper:
  (a) predicted vs. actual sequence length, scatter + Pearson R^2
  (b) activity error vs. sequence length
  (c) per-proxy activity error vs. that proxy's |SCOPE coefficient|
  (d) ground-truth vs. predicted activity trace for one representative window

Usage:
    python3 scripts/plot_pace_fig6_analog.py --block core --run-dir data/pace_results/core_std \
        --scope-model data/scope_results/model_labels_liberty_core.npz --stop-prior-gamma 2
"""
import argparse
import json
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pace_tokenizer import VOCAB  # noqa: E402
from pace_model import PACESeq2Seq  # noqa: E402
from train_pace import PAD_ID  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLOR_OURS = "#0e9188"
COLOR_TEXT = "#1b1e1f"
COLOR_MUTED = "#5b6469"
COLOR_GRID = "#e1e0d9"
COLOR_BG = "#fcfcfb"
COLOR_IDEAL = "#b5601f"


def style_axis(ax):
    ax.yaxis.grid(True, color=COLOR_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="both", length=0, labelsize=8.5, colors=COLOR_MUTED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", default="core")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--scope-model", default=None)
    ap.add_argument("--stop-prior-gamma", type=float, default=2.0)
    ap.add_argument("--len-input", default="lstm_counts")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.load(open(os.path.join(ROOT, "data/pace", args.block, "meta.json")))
    target_bases = meta["target_bases"]
    model = PACESeq2Seq(len(VOCAB), len(target_bases) + 1, 32, 96, 2, PAD_ID,
                        dropout=0.5, len_input=args.len_input).to(device)
    model.load_state_dict(torch.load(os.path.join(ROOT, args.run_dir, "model.pt"), map_location=device))
    model.eval()

    examples = pickle.load(open(os.path.join(ROOT, "data/pace", f"{args.block}_test", "examples.pkl"), "rb"))

    true_lens, pred_lens, act_errs = [], [], []
    per_proxy_correct = np.zeros(len(target_bases))
    per_proxy_total = np.zeros(len(target_bases))
    best_window = None  # (idx, n, true_activity, pred_activity, true_len, pred_len)

    with torch.no_grad():
        for i, ex in enumerate(examples):
            true_len = ex["target"].shape[0]  # includes the STOP row, matching pred_len's convention
            tokens = torch.tensor(ex["token_ids"], dtype=torch.long, device=device).unsqueeze(0)
            lengths = torch.tensor([len(ex["token_ids"])])
            logits, _ = model(tokens, lengths, target=None, max_len=true_len + 20,
                               stop_prior_gamma=args.stop_prior_gamma)
            probs = torch.sigmoid(logits)[0].cpu().numpy()
            stop_idx = np.nonzero(probs[:, -1] > 0.5)[0]
            pred_len = int(stop_idx[0]) + 1 if len(stop_idx) else probs.shape[0]

            true_lens.append(true_len)
            pred_lens.append(pred_len)

            n = min(pred_len, true_len)
            pred_bin = (probs[:n, :-1] > 0.5).astype(np.float64)
            true_bin = ex["target"][:n, :-1]
            match = (pred_bin == true_bin)
            act_errs.append(100 * (1 - match.mean()))
            per_proxy_correct += match.sum(axis=0)
            per_proxy_total += n

            if true_len > 60 and (best_window is None or abs(n - 80) < abs(best_window[1] - 80)):
                best_window = (i, n, true_bin, pred_bin, true_len, pred_len)

    true_lens, pred_lens, act_errs = np.array(true_lens, float), np.array(pred_lens, float), np.array(act_errs)
    r2 = stats.pearsonr(true_lens, pred_lens)[0] ** 2
    mape_len = float(np.mean(np.abs(pred_lens - true_lens) / true_lens * 100))
    per_proxy_acc = per_proxy_correct / np.maximum(per_proxy_total, 1)
    per_proxy_err = 100 * (1 - per_proxy_acc)

    coef_w = np.zeros(len(target_bases))
    if args.scope_model:
        d = np.load(os.path.join(ROOT, args.scope_model), allow_pickle=True)
        names, coef = list(d["feature_names"]), d["coef"]
        base_idx = {b: i for i, b in enumerate(target_bases)}
        for name, c in zip(names, coef):
            sig = name.split("::", 1)[1]
            base = sig[:-len("__temporal")] if sig.endswith("__temporal") else sig
            if base in base_idx:
                coef_w[base_idx[base]] = max(coef_w[base_idx[base]], abs(float(c)))

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.5), dpi=200, facecolor=COLOR_BG)
    fig.suptitle(f"Our PACE Qualitative Results ({args.block}, held-out)", fontsize=14.5,
                 fontweight="bold", color=COLOR_TEXT, y=0.985)
    fig.text(0.5, 0.955, "Same shape as the paper's Fig. 6, built from our own held-out predictions.",
              ha="center", fontsize=9, color=COLOR_MUTED, style="italic")

    ax = axes[0, 0]
    lim = max(true_lens.max(), pred_lens.max()) * 1.05
    ax.plot([0, lim], [0, lim], color=COLOR_IDEAL, linestyle="--", linewidth=1, label="ideal", zorder=2)
    ax.scatter(true_lens, pred_lens, s=14, color=COLOR_OURS, alpha=0.5, zorder=3)
    ax.set_xlabel("Actual sequence length (cycles)", fontsize=9.5, color=COLOR_MUTED)
    ax.set_ylabel("Predicted sequence length", fontsize=9.5, color=COLOR_MUTED)
    ax.set_title(f"(a) Length: R$^2$={r2:.3f}, MAPE={mape_len:.1f}%", fontsize=10.5, fontweight="bold", color=COLOR_TEXT)
    ax.legend(frameon=False, fontsize=8)
    style_axis(ax)

    ax = axes[0, 1]
    ax.scatter(true_lens, act_errs, s=14, color=COLOR_OURS, alpha=0.5, zorder=3)
    ax.set_xlabel("Sequence length (cycles)", fontsize=9.5, color=COLOR_MUTED)
    ax.set_ylabel("Activity error (%)", fontsize=9.5, color=COLOR_MUTED)
    ax.set_title("(b) Activity error vs. length", fontsize=10.5, fontweight="bold", color=COLOR_TEXT)
    style_axis(ax)

    ax = axes[1, 0]
    ax.scatter(coef_w, per_proxy_err, s=36, color=COLOR_OURS, zorder=3)
    for i, b in enumerate(target_bases):
        ax.annotate(b.split(".")[-1], (coef_w[i], per_proxy_err[i]), fontsize=6.5,
                    color=COLOR_MUTED, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("|SCOPE coefficient| for this proxy", fontsize=9.5, color=COLOR_MUTED)
    ax.set_ylabel("Activity error (%)", fontsize=9.5, color=COLOR_MUTED)
    ax.set_title("(c) Per-proxy error vs. power-model weight", fontsize=10.5, fontweight="bold", color=COLOR_TEXT)
    style_axis(ax)

    ax = axes[1, 1]
    if best_window is not None:
        _, n, true_bin, pred_bin, tlen, plen = best_window
        combo = np.vstack([true_bin.T, np.full((1, n), np.nan), pred_bin.T])
        ax.imshow(combo, cmap="Greys", aspect="auto", interpolation="nearest", vmin=0, vmax=1)
        ax.set_yticks([])
        ax.set_xlabel("Cycle", fontsize=9.5, color=COLOR_MUTED)
        ax.set_title(f"(d) One window: RTL truth (top) vs. PACE (bottom)\ntrue len={tlen}, pred len={plen}",
                     fontsize=10, fontweight="bold", color=COLOR_TEXT)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)

    fig.text(0.5, 0.01, "Source: scripts/plot_pace_fig6_analog.py, run against the held-out test set (bitops, muldiv_mix).",
              ha="center", fontsize=7.5, color=COLOR_MUTED, style="italic")
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    out = os.path.join(ROOT, f"paper_reproduction/figures/fig6_analog_pace_{args.block}.png")
    fig.savefig(out, facecolor=COLOR_BG, bbox_inches="tight")
    print(f"wrote {out}")
    print(f"length R^2={r2:.3f} MAPE={mape_len:.2f}% activity_err_mean={act_errs.mean():.2f}%")


if __name__ == "__main__":
    main()
