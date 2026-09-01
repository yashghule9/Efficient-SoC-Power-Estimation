#!/usr/bin/env python3
"""Compare our SCOPE pilot results against the paper's own published
numbers -- NOT an apples-to-apples benchmark (different chip, node, and
toolchain; see docs/scope_results.png / README for our own numbers'
provenance). The paper gives exact (proxy count, MAPE) pairs only for
Shakti C-class (Table V, its block-ordering ablation, SCOPE row): 123
proxies, 3.18% MAPE. That's the fairest single comparison point
available in the text -- everything else in the paper (Table IV's other
two designs, Fig. 5's scatter) is either proxy-count-only or has no
extractable exact values.

Usage:
    python3 scripts/plot_scope_results.py   # (if not already run)
    python3 scripts/plot_paper_comparison.py
    -> docs/paper_comparison.png
"""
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


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 6.3), dpi=200, facecolor=COLOR_BG)
    fig.suptitle("Our SCOPE Pilot vs. the Paper's Published Numbers", fontsize=15.5,
                 fontweight="bold", color=COLOR_TEXT, y=0.975)
    fig.text(0.5, 0.895,
              "NOT an apples-to-apples benchmark: paper = real Shakti C-class chip, 45nm academic PDK, "
              "Synopsys toolchain, held-out configurations.\n"
              "Ours = PicoRV32 pilot core, sky130 open PDK, free toolchain, held-out benchmarks. "
              "Shown side by side to sanity-check our numbers are in a plausible range.",
              ha="center", fontsize=8.7, color=COLOR_WARN, style="italic")

    # ---- panel 1: MAPE ----
    ax = axes[0]
    labels = ["Paper\nShakti C-class\n(SCOPE, Table V)", "Ours\ncore\n(sky130, held-out)",
              "Ours\nmuldiv\n(sky130, held-out)"]
    values = [3.18, 3.38, 5.57]
    colors = [COLOR_PAPER, COLOR_OURS, COLOR_OURS]
    bars = ax.bar(labels, values, color=colors, width=0.55, zorder=3)
    for bar, v in zip(bars, values):
        ax.annotate(f"{v:.2f}%", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    fontsize=11, fontweight="bold", color=COLOR_TEXT)
    ax.set_ylabel("MAPE (%)", fontsize=10, color=COLOR_MUTED)
    ax.set_title("Power estimation error", fontsize=12, fontweight="bold", color=COLOR_TEXT, pad=10)
    ax.set_ylim(0, 7)
    ax.yaxis.grid(True, color=COLOR_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(COLOR_GRID)
    ax.tick_params(axis="both", length=0, labelsize=9, colors=COLOR_MUTED)

    # ---- panel 2: proxy count ----
    ax = axes[1]
    labels2 = ["Paper\nShakti C-class\n(4 blocks, SCOPE)", "Ours\nPicoRV32\n(2 blocks)"]
    values2 = [123, 22]
    bars2 = ax.bar(labels2, values2, color=[COLOR_PAPER, COLOR_OURS], width=0.45, zorder=3)
    for bar, v in zip(bars2, values2):
        ax.annotate(str(v), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    fontsize=11, fontweight="bold", color=COLOR_TEXT)
    ax.set_ylabel("distinct power proxies selected", fontsize=10, color=COLOR_MUTED)
    ax.set_title("Proxy count (design scale differs a lot)", fontsize=12, fontweight="bold",
                 color=COLOR_TEXT, pad=10)
    ax.set_ylim(0, 145)
    ax.yaxis.grid(True, color=COLOR_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(COLOR_GRID)
    ax.tick_params(axis="both", length=0, labelsize=9, colors=COLOR_MUTED)

    fig.text(0.5, 0.015,
              "Paper numbers: Table V (Shakti C-class SCOPE-ordering row). Our numbers: "
              "data/scope_results/pilot_run_labels_liberty.json (sky130-grounded power model, held-out benchmarks).",
              ha="center", fontsize=8, color=COLOR_MUTED, style="italic")

    fig.tight_layout(rect=[0, 0.035, 1, 0.85])
    out_path = os.path.join(root, "docs/paper_comparison.png")
    fig.savefig(out_path, facecolor=COLOR_BG, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
