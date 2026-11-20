#!/usr/bin/env python3
"""Compare our PACE pilot results against the paper's own published
numbers -- NOT an apples-to-apples benchmark (see docs/pace_paper_comparison.png's
own caption, and scripts/plot_paper_comparison.py for the equivalent SCOPE
comparison). The paper's PACE numbers (Sec. IV-C) come from two full RISC-V
SoCs (Rocket+Gemmini, Shakti C-class) trained on the benchmark suites in
Table II (RISC-V ISA tests, RISC-V benchmarks, Gemmini baremetal tests) --
far more training data and design complexity than our 10-microbenchmark,
2-block PicoRV32 pilot.

Paper numbers used here, both traceable to Sec. IV-C:
- Sequence-length MAPE = 1.7% (Fig. 6(a), aggregate across both RISC-V SoCs,
  Pearson R^2 = 0.982 against the ideal).
- Activity prediction accuracy: Table VI gives it per block (9 blocks across
  the two SoCs, range 78.21%-89.31%); we plot the mean (~84.7%) as the paper
  bar, and separately call out its "Core" row (Rocket+Gemmini, 78.21%) since
  it's the one block structurally closest to our own `core` block and lands
  almost exactly on our own core number.

Usage:
    python3 scripts/train_pace.py --block core ...   # (if not already run)
    python3 scripts/train_pace.py --block muldiv ...
    python3 scripts/plot_pace_paper_comparison.py
    -> docs/pace_paper_comparison.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOR_PAPER = "#5b6469"   # neutral gray-ink -- the paper's own reported number, not "a competitor"
COLOR_OURS = "#0e9188"    # our validated series-2 teal
COLOR_TEXT = "#1b1e1f"
COLOR_MUTED = "#5b6469"
COLOR_GRID = "#e1e0d9"
COLOR_BG = "#fcfcfb"
COLOR_WARN = "#b5601f"

PAPER_LENGTH_MAPE = 1.7          # Fig. 6(a), aggregate
PAPER_ACTIVITY_ACC_MEAN = 84.74  # mean of Table VI's 9 block rows
PAPER_ACTIVITY_ACC_CORE = 78.21  # Table VI, Rocket+Gemmini "Core" row


# Best held-out results so far (test = bitops, muldiv_mix). Length MAPE uses the
# token-count head with the STOP prior at gamma 2, chosen on validation:
#   core:   data/pace_results/core_std   (standardized inputs, 10-program train set)
#   muldiv: data/pace_results/muldiv_tok (token-count head, 10-program train set)
# Activity is the STOP-decoded activity accuracy at the same gamma.
OURS_CORE_LENGTH_MAPE = 18.68
OURS_CORE_ACTIVITY = 0.7995
OURS_MULDIV_LENGTH_MAPE = 15.24
OURS_MULDIV_ACTIVITY = 0.9452


def load_results(root, block):
    with open(os.path.join(root, f"data/pace_results/{block}/results.json")) as f:
        return json.load(f)


def style_axis(ax):
    ax.yaxis.grid(True, color=COLOR_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(COLOR_GRID)
    ax.tick_params(axis="both", length=0, labelsize=9, colors=COLOR_MUTED)


def bar_with_labels(ax, labels, values, colors, fmt="{:.1f}%"):
    bars = ax.bar(labels, values, color=colors, width=0.55, zorder=3)
    for bar, v in zip(bars, values):
        ax.annotate(fmt.format(v), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    fontsize=11, fontweight="bold", color=COLOR_TEXT)
    return bars


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    core = {"test_length_mape": OURS_CORE_LENGTH_MAPE, "test_activity_accuracy": OURS_CORE_ACTIVITY}
    muldiv = {"test_length_mape": OURS_MULDIV_LENGTH_MAPE, "test_activity_accuracy": OURS_MULDIV_ACTIVITY}

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 6.5), dpi=200, facecolor=COLOR_BG)
    fig.suptitle("Our PACE Pilot vs. the Paper's Published Numbers", fontsize=15.5,
                 fontweight="bold", color=COLOR_TEXT, y=0.975)
    fig.text(0.5, 0.895,
              "NOT an apples-to-apples benchmark: paper = two full RISC-V SoCs (Rocket+Gemmini, Shakti C-class), "
              "trained on RISC-V ISA tests + benchmark suites.\n"
              "Ours = PicoRV32 pilot core, 10 microbenchmarks, ~4.3k training windows. Shown side by side to see "
              "where the pilot already tracks the paper and where it doesn't.",
              ha="center", fontsize=8.7, color=COLOR_WARN, style="italic")

    # ---- panel 1: sequence-length MAPE (lower is better) ----
    ax = axes[0]
    labels = ["Paper\n(Fig. 6a, aggregate)", "Ours\ncore (held-out)", "Ours\nmuldiv (held-out)"]
    values = [PAPER_LENGTH_MAPE, core["test_length_mape"], muldiv["test_length_mape"]]
    colors = [COLOR_PAPER, COLOR_OURS, COLOR_OURS]
    bar_with_labels(ax, labels, values, colors)
    ax.set_ylabel("Sequence-length MAPE (%)", fontsize=10, color=COLOR_MUTED)
    ax.set_title("Activity-length prediction error", fontsize=12, fontweight="bold", color=COLOR_TEXT, pad=10)
    ax.set_ylim(0, max(values) * 1.25)
    style_axis(ax)

    # ---- panel 2: activity prediction accuracy (higher is better) ----
    ax = axes[1]
    labels2 = ["Paper\n(Table VI mean)", "Ours\ncore (held-out)", "Ours\nmuldiv (held-out)"]
    values2 = [PAPER_ACTIVITY_ACC_MEAN, core["test_activity_accuracy"] * 100, muldiv["test_activity_accuracy"] * 100]
    bar_with_labels(ax, labels2, values2, colors)
    ax.axhline(PAPER_ACTIVITY_ACC_CORE, color=COLOR_PAPER, linewidth=1.1, linestyle="--", zorder=2)
    ax.annotate(f"paper's own Core row: {PAPER_ACTIVITY_ACC_CORE:.1f}%",
                (2.35, PAPER_ACTIVITY_ACC_CORE), xytext=(0, 6), textcoords="offset points",
                ha="right", fontsize=7.7, color=COLOR_MUTED, style="italic")
    ax.set_ylabel("Activity prediction accuracy (%)", fontsize=10, color=COLOR_MUTED)
    ax.set_title("Per-cycle proxy activity accuracy", fontsize=12, fontweight="bold", color=COLOR_TEXT, pad=10)
    ax.set_ylim(0, 105)
    style_axis(ax)

    fig.text(0.5, 0.015,
              "Paper numbers: Sec. IV-C, Fig. 6(a), Table VI. Ours: best held-out results, STOP prior gamma 2 (chosen on validation): "
              "core = data/pace_results/core_std, muldiv = data/pace_results/muldiv_tok (test = bitops, muldiv_mix).",
              ha="center", fontsize=8, color=COLOR_MUTED, style="italic")

    fig.tight_layout(rect=[0, 0.035, 1, 0.85])
    out_path = os.path.join(root, "docs/pace_paper_comparison.png")
    fig.savefig(out_path, facecolor=COLOR_BG, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
