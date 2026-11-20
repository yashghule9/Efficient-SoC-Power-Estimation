#!/usr/bin/env python3
"""Compare our RECALL pilot against the paper's own published numbers --
NOT an apples-to-apples benchmark (same spirit as plot_paper_comparison.py
for SCOPE and plot_pace_paper_comparison.py for PACE). The paper reports,
in Sec. IV-E's own text: Rocket+Gemmini reaches under 10% mean MAPE on
unseen configurations with 14 actively-selected configurations (out of
126 total); Shakti C-class reaches it with 10 (out of 144 total).

Usage:
    python3 scripts/recall_active_learning.py --block muldiv   # (if not already run)
    python3 scripts/plot_recall_paper_comparison.py
    -> docs/recall_paper_comparison.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOR_PAPER = "#5b6469"
COLOR_OURS = "#0e9188"
COLOR_TEXT = "#1b1e1f"
COLOR_MUTED = "#5b6469"
COLOR_GRID = "#e1e0d9"
COLOR_BG = "#fcfcfb"
COLOR_WARN = "#b5601f"

PAPER_K_ROCKET = 14     # Sec. IV-E text, Rocket+Gemmini
PAPER_K_SHAKTI = 10     # Sec. IV-E text, Shakti C-class
PAPER_SPACE_ROCKET = 126
PAPER_SPACE_SHAKTI = 144


def first_k_under(results, threshold=10.0):
    for k in sorted(int(k) for k in results):
        if results[str(k)] < threshold:
            return k
    return None


def style_axis(ax):
    ax.yaxis.grid(True, color=COLOR_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(COLOR_GRID)
    ax.tick_params(axis="both", length=0, labelsize=9, colors=COLOR_MUTED)


def bar_with_labels(ax, labels, values, colors, fmt="{:.0f}"):
    bars = ax.bar(labels, values, color=colors, width=0.6, zorder=3)
    for bar, v in zip(bars, values):
        ax.annotate(fmt.format(v), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    fontsize=11, fontweight="bold", color=COLOR_TEXT)
    return bars


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "data/recall_results_muldiv.json")) as f:
        data = json.load(f)
    ours_k = first_k_under(data["results"]["recall"], 10.0)

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 6.3), dpi=200, facecolor=COLOR_BG)
    fig.suptitle("Our RECALL Pilot vs. the Paper's Published Numbers", fontsize=15.5,
                 fontweight="bold", color=COLOR_TEXT, y=0.975)
    fig.text(0.5, 0.895,
              "NOT an apples-to-apples benchmark: paper = two full RISC-V SoCs, 126-144-configuration spaces "
              "(cache sets/ways, replacement policy, accelerator sizing).\n"
              "Ours = PicoRV32 pilot, 16-configuration space (4 binary microarchitecture params). Fewer labels "
              "needed is expected at this scale, not a win -- shown for the mechanism, not the number.",
              ha="center", fontsize=8.3, color=COLOR_WARN, style="italic")

    ax = axes[0]
    labels = ["Paper\nRocket+Gemmini", "Paper\nShakti C-class", "Ours\nmuldiv"]
    values = [PAPER_K_ROCKET, PAPER_K_SHAKTI, ours_k]
    colors = [COLOR_PAPER, COLOR_PAPER, COLOR_OURS]
    bar_with_labels(ax, labels, values, colors)
    ax.set_ylabel("Labeled configs needed for <10% error", fontsize=9.5, color=COLOR_MUTED)
    ax.set_title("Active-learning label efficiency", fontsize=12, fontweight="bold", color=COLOR_TEXT, pad=10)
    ax.set_ylim(0, max(values) * 1.35)
    style_axis(ax)

    ax = axes[1]
    labels2 = ["Paper\nRocket+Gemmini", "Paper\nShakti C-class", "Ours\nPicoRV32"]
    values2 = [PAPER_SPACE_ROCKET, PAPER_SPACE_SHAKTI, 16]
    bar_with_labels(ax, labels2, values2, [COLOR_PAPER, COLOR_PAPER, COLOR_OURS])
    ax.set_ylabel("total configurations in the design space", fontsize=9.5, color=COLOR_MUTED)
    ax.set_title("Config-space scale (why fewer labels isn't a win)", fontsize=11.5, fontweight="bold",
                 color=COLOR_TEXT, pad=10)
    ax.set_ylim(0, max(values2) * 1.25)
    style_axis(ax)

    fig.text(0.5, 0.015,
              f"Paper numbers: Sec. IV-E text (Rocket+Gemmini 14/126, Shakti C-class 10/144). "
              f"Ours: data/recall_results_muldiv.json, first K where RECALL's held-out MAPE < 10% (K={ours_k}, "
              f"out of 16 total configs).",
              ha="center", fontsize=8, color=COLOR_MUTED, style="italic")

    fig.tight_layout(rect=[0, 0.035, 1, 0.85])
    out_path = os.path.join(root, "docs/recall_paper_comparison.png")
    fig.savefig(out_path, facecolor=COLOR_BG, bbox_inches="tight")
    print(f"wrote {out_path} (ours first-K-under-10%: {ours_k})")


if __name__ == "__main__":
    main()
