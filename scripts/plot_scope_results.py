#!/usr/bin/env python3
"""Render SCOPE's held-out results as a presentation-ready PNG, straight
from data/scope_results/pilot_run_labels{,_liberty}.json -- no numbers
retyped by hand.

Usage:
    python3 scripts/plot_scope_results.py
    -> docs/scope_results.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# validated categorical pair (dataviz skill validator, light mode: PASS all checks)
COLOR_TRAIN = "#b5601f"
COLOR_TEST = "#0e9188"
COLOR_TEXT = "#1b1e1f"
COLOR_MUTED = "#5b6469"
COLOR_GRID = "#e1e0d9"
COLOR_BG = "#fcfcfb"


def load(path):
    with open(path) as f:
        return json.load(f)


def grouped_bars(ax, groups, values_train, values_test, ylabel, ymax, fmt):
    x = range(len(groups))
    width = 0.32
    bars_train = ax.bar([i - width / 2 for i in x], values_train, width,
                         label="Train", color=COLOR_TRAIN, zorder=3)
    bars_test = ax.bar([i + width / 2 for i in x], values_test, width,
                        label="Held-out test", color=COLOR_TEST, zorder=3)

    for bars, vals in [(bars_train, values_train), (bars_test, values_test)]:
        for bar, v in zip(bars, vals):
            ax.annotate(fmt(v), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9.5, color=COLOR_TEXT,
                        fontweight="bold")

    ax.set_xticks(list(x))
    ax.set_xticklabels(groups, fontsize=10.5)
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel, fontsize=10, color=COLOR_MUTED)
    ax.yaxis.grid(True, color=COLOR_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(COLOR_GRID)
    ax.tick_params(axis="both", length=0, labelsize=9.5, colors=COLOR_MUTED)


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    synth = load(os.path.join(root, "data/scope_results/pilot_run_labels.json"))["results"]
    real = load(os.path.join(root, "data/scope_results/pilot_run_labels_liberty.json"))["results"]

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.8), dpi=200, facecolor=COLOR_BG)
    fig.suptitle("SCOPE Pilot: Held-Out Results (PicoRV32)", fontsize=16, fontweight="bold",
                 color=COLOR_TEXT, y=0.975)
    fig.text(0.5, 0.935,
              "Trained on 6 microbenchmarks, evaluated on 2 held out entirely "
              "(bitops, muldiv_mix) — never seen during training",
              ha="center", fontsize=10, color=COLOR_MUTED)

    groups = ["core", "muldiv"]

    # top row: R^2
    grouped_bars(axes[0, 0], groups,
                 [synth["core"]["train_r2"], synth["muldiv"]["train_r2"]],
                 [synth["core"]["test_r2"], synth["muldiv"]["test_r2"]],
                 ylabel="R²", ymax=1.0, fmt=lambda v: f"{v:.2f}")
    axes[0, 0].set_title("R² — synthetic power model", fontsize=11.5,
                          color=COLOR_TEXT, fontweight="bold", pad=10)

    grouped_bars(axes[0, 1], groups,
                 [real["core"]["train_r2"], real["muldiv"]["train_r2"]],
                 [real["core"]["test_r2"], real["muldiv"]["test_r2"]],
                 ylabel="R²", ymax=1.0, fmt=lambda v: f"{v:.2f}")
    axes[0, 1].set_title("R² — real sky130 power model", fontsize=11.5,
                          color=COLOR_TEXT, fontweight="bold", pad=10)

    # bottom row: MAPE
    grouped_bars(axes[1, 0], groups,
                 [synth["core"]["train_mape"], synth["muldiv"]["train_mape"]],
                 [synth["core"]["test_mape"], synth["muldiv"]["test_mape"]],
                 ylabel="MAPE (%)", ymax=13, fmt=lambda v: f"{v:.1f}%")
    axes[1, 0].set_title("MAPE — synthetic power model", fontsize=11.5,
                          color=COLOR_TEXT, fontweight="bold", pad=10)

    grouped_bars(axes[1, 1], groups,
                 [real["core"]["train_mape"], real["muldiv"]["train_mape"]],
                 [real["core"]["test_mape"], real["muldiv"]["test_mape"]],
                 ylabel="MAPE (%)", ymax=13, fmt=lambda v: f"{v:.1f}%")
    axes[1, 1].set_title("MAPE — real sky130 power model", fontsize=11.5,
                          color=COLOR_TEXT, fontweight="bold", pad=10)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.895),
               ncol=2, frameon=False, fontsize=10.5)

    fig.text(0.5, 0.012,
              "core: 9 proxies selected out of 8,148 candidate features  •  "
              "muldiv: 13 proxies selected out of 2,446 (7 own + 6 reused from core)",
              ha="center", fontsize=9, color=COLOR_MUTED, style="italic")

    fig.tight_layout(rect=[0, 0.035, 1, 0.87])

    out_path = os.path.join(root, "docs/scope_results.png")
    fig.savefig(out_path, facecolor=COLOR_BG, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
