#!/usr/bin/env python3
"""PACE's seq2seq model (paper Sec. III-B.2, Fig. 3): an LSTM encoder
maps a tokenized transaction window to a context vector; an LSTM decoder
consumes that context autoregressively to produce the cyclewise power
proxy activity trace for the window, one cycle at a time, until it
emits a STOP bit.

Encoder input:  tokenized transaction window (scripts/pace_tokenizer.py)
Decoder output: per cycle, sigmoid probabilities over (M power proxies + 1
                 STOP bit); thresholded at 0.5 for the binary activity trace.

One model is trained per block, since each block has its own selected
power proxies (SCOPE's output) as the prediction target.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_layers: int, pad_id: int,
                 dropout: float = 0.0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers, batch_first=True,
                             dropout=dropout if num_layers > 1 else 0.0)

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor):
        # token_ids: (batch, seq_len)
        emb = self.embedding(token_ids)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h, c) = self.lstm(packed)
        return h, c  # each: (num_layers, batch, hidden_dim) -- the context vector


class Decoder(nn.Module):
    def __init__(self, output_dim: int, hidden_dim: int, num_layers: int, dropout: float = 0.0):
        super().__init__()
        self.output_dim = output_dim
        self.lstm = nn.LSTM(output_dim, hidden_dim, num_layers, batch_first=True,
                             dropout=dropout if num_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, prev_step: torch.Tensor, h: torch.Tensor, c: torch.Tensor):
        # prev_step: (batch, 1, output_dim) -- previous cycle's (proxies, stop) vector
        out, (h, c) = self.lstm(prev_step, (h, c))
        logits = self.fc(self.drop(out))  # (batch, 1, output_dim), pre-sigmoid
        return logits, h, c


class PACESeq2Seq(nn.Module):
    """output_dim = M (this block's power proxies) + 1 (STOP bit)."""

    def __init__(self, vocab_size: int, output_dim: int, embed_dim: int, hidden_dim: int,
                 num_layers: int, pad_id: int, dropout: float = 0.0):
        super().__init__()
        self.output_dim = output_dim
        self.encoder = Encoder(vocab_size, embed_dim, hidden_dim, num_layers, pad_id, dropout=dropout)
        self.decoder = Decoder(output_dim, hidden_dim, num_layers, dropout=dropout)

    def forward(self, token_ids, lengths, target=None, max_len: int = 200,
                teacher_forcing: float = 0.5):
        """If `target` is given (batch, T, output_dim), trains with teacher
        forcing up to T steps. Otherwise runs autoregressively, stopping a
        sequence once its STOP-bit probability crosses 0.5 (or at max_len).
        Returns logits of shape (batch, T_out, output_dim).
        """
        batch = token_ids.size(0)
        device = token_ids.device
        h, c = self.encoder(token_ids, lengths)

        step_input = torch.zeros(batch, 1, self.output_dim, device=device)
        outputs = []

        T = target.size(1) if target is not None else max_len
        done = torch.zeros(batch, dtype=torch.bool, device=device)

        for t in range(T):
            logits, h, c = self.decoder(step_input, h, c)
            outputs.append(logits)

            if target is not None and torch.rand(1).item() < teacher_forcing:
                step_input = target[:, t:t + 1, :]
            else:
                step_input = torch.sigmoid(logits).detach()

            if target is None:
                stop_prob = torch.sigmoid(logits[:, 0, -1])
                done = done | (stop_prob > 0.5)
                if bool(done.all()):
                    break

        return torch.cat(outputs, dim=1)  # (batch, T_out, output_dim)


def pace_loss(logits: torch.Tensor, target: torch.Tensor, power_pred=None, power_true=None,
              mse_weight: float = 0.1):
    """BCE over activity + STOP bit, plus an optional MSE(power) term
    (paper: "adds the error in power, obtained using SCOPE power models,
    between the ground-truth activity and the predicted activity") --
    the mse term needs a SCOPE model wired in to convert activity ->
    power, added once that plumbing exists; BCE alone is a valid loss on
    its own in the meantime.
    """
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target)
    if power_pred is not None and power_true is not None:
        mse = nn.functional.mse_loss(power_pred, power_true)
        return bce + mse_weight * mse
    return bce
