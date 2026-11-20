#!/usr/bin/env python3
"""Plot RECALL's active-learning config selection vs. random sampling,
and the diversity/uncertainty ablation, for one block -- the project's
analog of the paper's Fig. 8 (error vs. K) and Fig. 9 (ablation).

Usage:
    python3 scripts/recall_active_learning.py --block muldiv   # (if not already run)
    python3 scripts/plot_recall_results.py --block muldiv
    -> docs/recall_results_<block>.png
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOR_RECALL = "#0e9188"
COLOR_RANDOM = "#5b6469"
COLOR_DIV = "#3b7dd8"
COLOR_UNC = "#b5601f"
COLOR_TEXT = "#1b1e1f"
COLOR_MUTED = "#5b6469"
COLOR_GRID = "#e1e0d9"
COLOR_BG = "#fcfcfb"


def style_axis(ax):
    ax.yaxis.grid(True, color=COLOR_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="both", length=0, labelsize=9, colors=COLOR_MUTED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", required=True)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, f"data/recall_results_{args.block}.json")) as f:
        data = json.load(f)
    res = data["results"]
    Ks = sorted(int(k) for k in res["recall"])
    y = data["y"]

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), dpi=200, facecolor=COLOR_BG)
    fig.suptitle(f"RECALL Pilot: Active-Learning Config Selection ({args.block})", fontsize=14.5,
                 fontweight="bold", color=COLOR_TEXT, y=0.98)
    fig.text(0.5, 0.905,
              f"16-config pool (4 binary PicoRV32 microarchitecture params), ground-truth power range "
              f"{min(y):.0f}-{max(y):.0f} (Milestone-A, {args.block}). Error = held-out MAPE on the unseen configs.",
              ha="center", fontsize=8.5, color=COLOR_MUTED, style="italic")

    ax = axes[0]
    ax.plot(Ks, [res["recall"][str(k)] for k in Ks], marker="o", color=COLOR_RECALL, linewidth=2, label="RECALL", zorder=3)
    ax.plot(Ks, [res["random"][str(k)] for k in Ks], marker="o", color=COLOR_RANDOM, linewidth=2,
            linestyle="--", label="Random", zorder=3)
    ax.set_xlabel("Labeled configs (K)", fontsize=10, color=COLOR_MUTED)
    ax.set_ylabel("Held-out power MAPE (%)", fontsize=10, color=COLOR_MUTED)
    ax.set_title("RECALL vs. random sampling", fontsize=11.5, fontweight="bold", color=COLOR_TEXT)
    ax.legend(frameon=False, fontsize=9)
    style_axis(ax)

    ax = axes[1]
    ax.plot(Ks, [res["recall"][str(k)] for k in Ks], marker="o", color=COLOR_RECALL, linewidth=2, label="RECALL (div x unc)", zorder=3)
    ax.plot(Ks, [res["diversity_only"][str(k)] for k in Ks], marker="s", color=COLOR_DIV, linewidth=1.6,
            linestyle=":", label="Diversity only", zorder=3)
    ax.plot(Ks, [res["uncertainty_only"][str(k)] for k in Ks], marker="^", color=COLOR_UNC, linewidth=1.6,
            linestyle=":", label="Uncertainty only", zorder=3)
    ax.set_xlabel("Labeled configs (K)", fontsize=10, color=COLOR_MUTED)
    ax.set_ylabel("Held-out power MAPE (%)", fontsize=10, color=COLOR_MUTED)
    ax.set_title("Acquisition-function ablation", fontsize=11.5, fontweight="bold", color=COLOR_TEXT)
    ax.legend(frameon=False, fontsize=9)
    style_axis(ax)

    fig.text(0.5, 0.01,
              "Pilot scope: GP surrogate predicts one scalar (mean power over a fixed 4-benchmark suite) per "
              "config, not the paper's full per-cycle unified model. Source: scripts/recall_active_learning.py.",
              ha="center", fontsize=7.5, color=COLOR_MUTED, style="italic")

    fig.tight_layout(rect=[0, 0.045, 1, 0.87])
    out_path = os.path.join(root, f"docs/recall_results_{args.block}.png")
    fig.savefig(out_path, facecolor=COLOR_BG, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
