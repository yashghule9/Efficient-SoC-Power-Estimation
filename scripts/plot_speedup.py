#!/usr/bin/env python3
"""Our own version of the paper's Fig. 7 speedup chart -- real measured
wall-clock time (scripts/measure_speedup_rtl.py + measure_speedup.py),
not an estimate.

Usage:
    python3 scripts/plot_speedup.py --benches bitops muldiv_mix
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLOR_RTL = "#5b6469"
COLOR_FEAT = "#b5601f"
COLOR_PACE = "#0e9188"
COLOR_TEXT = "#1b1e1f"
COLOR_MUTED = "#5b6469"
COLOR_GRID = "#e1e0d9"
COLOR_BG = "#fcfcfb"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def style_axis(ax):
    ax.yaxis.grid(True, color=COLOR_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="both", length=0, labelsize=9, colors=COLOR_MUTED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benches", nargs="+", default=["bitops", "muldiv_mix"])
    args = ap.parse_args()

    data = {b: json.load(open(os.path.join(ROOT, f"paper_reproduction/figures/speedup_{b}.json"))) for b in args.benches}

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.8), dpi=200, facecolor=COLOR_BG)
    fig.suptitle("Our Measured Inference Speedup (core, held-out)", fontsize=14.5,
                 fontweight="bold", color=COLOR_TEXT, y=0.98)
    fig.text(0.5, 0.905, "Real wall-clock time, not estimated. RTL path reuses an already-built "
              "Verilator model (one-time compile not counted, same convention the paper uses).",
              ha="center", fontsize=8.5, color=COLOR_MUTED, style="italic")

    ax = axes[0]
    x = np.arange(len(args.benches))
    w = 0.35
    sim = [data[b]["rtl_sim_s"] for b in args.benches]
    feat = [data[b]["feature_extract_s"] for b in args.benches]
    pace = [data[b]["pace_inference_s"] for b in args.benches]
    ax.bar(x - w/2, sim, w, color=COLOR_RTL, label="Verilator sim", zorder=3)
    ax.bar(x - w/2, feat, w, bottom=sim, color=COLOR_FEAT, label="feature extraction (Python)", zorder=3)
    ax.bar(x + w/2, pace, w, color=COLOR_PACE, label="PACE inference (batched)", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(args.benches, fontsize=9.5)
    ax.set_ylabel("Wall-clock time (s, log scale)", fontsize=10, color=COLOR_MUTED)
    ax.set_yscale("log")
    ax.set_title("Where the time goes", fontsize=11.5, fontweight="bold", color=COLOR_TEXT)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    style_axis(ax)

    ax = axes[1]
    speedup = [data[b]["speedup"] for b in args.benches]
    bars = ax.bar(args.benches, speedup, color=COLOR_PACE, width=0.5, zorder=3)
    for bar, v in zip(bars, speedup):
        ax.annotate(f"{v:.0f}x", (bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center", fontsize=11,
                    fontweight="bold", color=COLOR_TEXT)
    ax.set_ylabel("Measured speedup (RTL+SCOPE / PACE+SCOPE)", fontsize=9.5, color=COLOR_MUTED)
    ax.set_title("End-to-end speedup", fontsize=11.5, fontweight="bold", color=COLOR_TEXT)
    ax.text(0.5, 0.93, "Unbatched (342 separate forward calls): 0.7-0.8x --\nPython/CUDA call overhead "
            "dominated. Fixed by batching.", transform=ax.transAxes, ha="center", va="top",
            fontsize=7.5, color=COLOR_FEAT, style="italic")
    style_axis(ax)

    fig.text(0.5, 0.01, "Source: scripts/measure_speedup_rtl.py + scripts/measure_speedup.py. "
              "Feature extraction (pure-Python VCD parsing) dominates our RTL-side time, not Verilator itself.",
              ha="center", fontsize=7.5, color=COLOR_MUTED, style="italic")
    fig.tight_layout(rect=[0, 0.03, 1, 0.87])
    out = os.path.join(ROOT, "paper_reproduction/figures/fig7_analog_speedup.png")
    fig.savefig(out, facecolor=COLOR_BG, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
