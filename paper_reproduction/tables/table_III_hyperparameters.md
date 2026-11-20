# Table III analog — Hyperparameters

**Paper's Table III** (ML-Power components, Rocket+Gemmini values in parentheses where they differ): PACE embedding/hidden/layers = 128/512/6; window size Nw = 10; optimizer Adam, LR 1e-3, batch 1024; epochs 150, patience 10; loss = BCE + 0.1xMSE(power). SCOPE MCP lambda/gamma = 0.01/3.0. RECALL: GP kernel = Radial Basis Function, optimizer L-BFGS.

**Ours**, read directly from current script defaults (`scripts/train_pace.py`, `scripts/run_scope.py`, `scripts/recall_active_learning.py`):

| Component | Parameter | Paper | Ours |
|---|---|---|---|
| PACE | Embedding / Hidden / Layers | 128 / 512 / 6 | 32 / 96 / 2 — a much smaller model, sized for a ~4,300-example pilot dataset, not the paper's full training suites |
| PACE | Window size Nw | 10 | 10 — matched exactly |
| PACE | Optimizer / LR / Batch | Adam / 1e-3 / 1024 | AdamW / 1e-3 / 32 — AdamW instead of Adam (added decoupled weight decay after diagnosing overfitting; see `train_pace.py` docstring) |
| PACE | Epochs / Early stopping | 150 / 10 | 40 / 15 |
| PACE | Loss | BCE + 0.1xMSE(power) | BCE (activity+STOP) + length-weighted cross-entropy over 32 length bins (`length_alpha=0.5`) — the paper's optional power-MSE term was never wired in (needs a differentiable SCOPE model in the loop, noted as future work in `pace_model.py`); replaced the paper's direct length regression with a classifier after finding the regression head memorized (see project guide, "Direct log-length regression head") |
| PACE (ours, not in paper) | STOP decode | first STOP-bit crossing 0.5 | STOP logit gets a decode-time prior from the length-bin distribution, weight `gamma` (chosen per block on validation: 2 for both `core` and `muldiv` in the current best runs) — our own addition, not in the paper |
| SCOPE | MCP lambda / gamma | 0.01 / 3.0 | alpha auto-searched per block to land 8-64 active features / gamma = 3.0 — gamma matches, lambda is a different parameterization (`run_scope.py`'s `fit_mcp` docstring: a stand-in for the paper's held-out grid search, which needs validation data we don't have a dedicated split for) |
| RECALL | GP kernel | Radial Basis Function | RBF + WhiteKernel(1e-3) (noise term added for numerical stability on 16 points) |
| RECALL | Optimizer | L-BFGS | `sklearn`'s default L-BFGS-B with 3 random restarts |
