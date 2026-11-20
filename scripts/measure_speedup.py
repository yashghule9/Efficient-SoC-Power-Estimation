#!/usr/bin/env python3
"""PACE-side timing + combine with scripts/measure_speedup_rtl.py's output
(run first, in WSL, where the Verilator binary runs). Our own version of
the paper's Fig. 7 speedup chart: not an estimate, actually timed.

Usage:
    python3 scripts/measure_speedup_rtl.py --bench bitops --block core \
        --scope-model data/scope_results/model_labels_liberty_core.npz   # (in WSL)
    python3 scripts/measure_speedup.py --bench bitops --block core \
        --run-dir data/pace_results/core_std --stop-prior-gamma 2
"""
import argparse
import json
import os
import pickle
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pace_tokenizer import VOCAB  # noqa: E402
from pace_model import PACESeq2Seq  # noqa: E402
from train_pace import PAD_ID  # noqa: E402


def pad_tokens(examples, device):
    lengths = torch.tensor([len(e["token_ids"]) for e in examples])
    tok = torch.full((len(examples), int(lengths.max())), PAD_ID, dtype=torch.long)
    for i, e in enumerate(examples):
        tok[i, :len(e["token_ids"])] = torch.tensor(e["token_ids"], dtype=torch.long)
    return tok.to(device), lengths

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--block", default="core")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--stop-prior-gamma", type=float, default=2.0)
    args = ap.parse_args()

    rtl_path = os.path.join(ROOT, f"paper_reproduction/figures/speedup_rtl_{args.bench}.json")
    if not os.path.exists(rtl_path):
        raise SystemExit(f"run scripts/measure_speedup_rtl.py --bench {args.bench} first (in WSL)")
    rtl = json.load(open(rtl_path))

    examples = pickle.load(open(os.path.join(ROOT, "data/pace", f"{args.block}_test", "examples.pkl"), "rb"))
    bench_examples = [e for e in examples if e["bench"] == args.bench]
    if not bench_examples:
        raise SystemExit(f"{args.bench} not in the held-out test set for {args.block}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.load(open(os.path.join(ROOT, "data/pace", args.block, "meta.json")))
    model = PACESeq2Seq(len(VOCAB), len(meta["target_bases"]) + 1, 32, 96, 2, PAD_ID, dropout=0.5).to(device)
    model.load_state_dict(torch.load(os.path.join(ROOT, args.run_dir, "model.pt"), map_location=device))
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Batched, not a Python loop of 342 separate forward calls: a real deployment
    # would batch windows together, and single-window calls mostly measure
    # Python/CUDA per-call launch overhead, not the model's actual cost.
    tokens, lengths = pad_tokens(bench_examples, device)

    with torch.no_grad():  # one untimed warm-up batch (first-call CUDA init shouldn't count)
        model(tokens, lengths, target=None, max_len=200, stop_prior_gamma=args.stop_prior_gamma)
        if device.type == "cuda":
            torch.cuda.synchronize()

    t0 = time.time()
    with torch.no_grad():
        model(tokens, lengths, target=None, max_len=200, stop_prior_gamma=args.stop_prior_gamma)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_pace = time.time() - t0
    pace_total = t_pace + rtl["scope_eval_s"]

    print(f"\n[{args.bench}] RTL + SCOPE:  sim={rtl['rtl_sim_s']:.3f}s  features={rtl['feature_extract_s']:.3f}s  "
          f"power-eval={rtl['scope_eval_s']:.4f}s  TOTAL={rtl['rtl_total_s']:.3f}s  ({rtl['n_cycles']} cycles)")
    print(f"[{args.bench}] PACE + SCOPE: pace-inference={t_pace:.3f}s ({len(bench_examples)} windows, "
          f"batched in one call, warm-up excluded, device={device})  power-eval={rtl['scope_eval_s']:.4f}s  "
          f"TOTAL={pace_total:.3f}s")
    print(f"[{args.bench}] measured speedup: {rtl['rtl_total_s'] / pace_total:.1f}x")

    out = dict(rtl, device=str(device), n_windows=len(bench_examples), pace_inference_s=t_pace,
               pace_total_s=pace_total, speedup=rtl["rtl_total_s"] / pace_total)
    out_path = os.path.join(ROOT, f"paper_reproduction/figures/speedup_{args.bench}.json")
    json.dump(out, open(out_path, "w"), indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
