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
        packed_out, (h, c) = self.lstm(packed)
        # outputs: (batch, seq_len, hidden_dim) -- every encoder timestep, not just the
        # final one. Needed for attention; also used to build the padding mask below.
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True,
                                                        total_length=token_ids.size(1))
        return outputs, h, c  # h, c each: (num_layers, batch, hidden_dim)


class Attention(nn.Module):
    """Luong "general" attention: lets the decoder look back at every encoder
    timestep instead of only the encoder's final (compressed) hidden state.

    Motivation (not in the paper -- our own addition): PACE's length error is
    concentrated on windows over 80 cycles, and it holds even on *training*
    windows of that length, which rules out memorization or a train/test gap.
    That's the signature of a fixed-size bottleneck -- the single encoder
    context vector loses information as the window grows, independent of how
    much training it gets. Attention removes that bottleneck directly, rather
    than the paper's own future-work suggestion of a full Transformer (Sec. V),
    which trades a data-hungrier architecture for the same fix at a much
    smaller training set than the paper used (~4-16k windows here).
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, dec_hidden: torch.Tensor, enc_outputs: torch.Tensor, enc_mask: torch.Tensor):
        # dec_hidden: (batch, hidden_dim); enc_outputs: (batch, src_len, hidden_dim);
        # enc_mask: (batch, src_len) bool, True = real token (not padding).
        scores = torch.bmm(self.W(dec_hidden).unsqueeze(1), enc_outputs.transpose(1, 2)).squeeze(1)
        scores = scores.masked_fill(~enc_mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)  # (batch, src_len)
        context = torch.bmm(attn.unsqueeze(1), enc_outputs).squeeze(1)  # (batch, hidden_dim)
        return context, attn


class Decoder(nn.Module):
    def __init__(self, output_dim: int, hidden_dim: int, num_layers: int, dropout: float = 0.0,
                 use_attention: bool = False):
        super().__init__()
        self.output_dim = output_dim
        self.use_attention = use_attention
        self.lstm = nn.LSTM(output_dim, hidden_dim, num_layers, batch_first=True,
                             dropout=dropout if num_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        if use_attention:
            self.attention = Attention(hidden_dim)
            self.combine = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, prev_step: torch.Tensor, h: torch.Tensor, c: torch.Tensor,
                enc_outputs: torch.Tensor = None, enc_mask: torch.Tensor = None):
        # prev_step: (batch, 1, output_dim) -- previous cycle's (proxies, stop) vector
        out, (h, c) = self.lstm(prev_step, (h, c))
        if self.use_attention:
            context, _ = self.attention(out.squeeze(1), enc_outputs, enc_mask)
            out = torch.tanh(self.combine(torch.cat([out.squeeze(1), context], dim=-1))).unsqueeze(1)
        logits = self.fc(self.drop(out))  # (batch, 1, output_dim), pre-sigmoid
        return logits, h, c


NUM_LEN_BINS = 32
LEN_BIN_WIDTH = 8


def len_to_bin(lengths: torch.Tensor) -> torch.Tensor:
    return (lengths // LEN_BIN_WIDTH).clamp(max=NUM_LEN_BINS - 1)


def bin_center(bins: torch.Tensor) -> torch.Tensor:
    return bins.float() * LEN_BIN_WIDTH + LEN_BIN_WIDTH / 2


def length_cdf(len_logits: torch.Tensor, max_len: int) -> torch.Tensor:
    """cdf[:, t] = P(L <= t+1) under the binned length distribution, where a
    window of length L has its STOP row at index L-1. Assumes uniform mass
    within each bin."""
    p = torch.softmax(len_logits, dim=-1)
    cum_before = torch.cumsum(p, dim=-1) - p
    x = torch.arange(1, max_len + 1, device=len_logits.device)
    b = (x // LEN_BIN_WIDTH).clamp(max=NUM_LEN_BINS - 1)
    frac = ((x % LEN_BIN_WIDTH) + 1).float() / LEN_BIN_WIDTH
    return cum_before[:, b] + p[:, b] * frac


class PACESeq2Seq(nn.Module):
    """output_dim = M (this block's power proxies) + 1 (STOP bit)."""

    def __init__(self, vocab_size: int, output_dim: int, embed_dim: int, hidden_dim: int,
                 num_layers: int, pad_id: int, dropout: float = 0.0, len_input: str = "lstm_counts",
                 use_attention: bool = False):
        super().__init__()
        assert len_input in ("lstm_counts", "counts")
        self.len_input = len_input
        self.use_attention = use_attention
        self.output_dim = output_dim
        self.encoder = Encoder(vocab_size, embed_dim, hidden_dim, num_layers, pad_id, dropout=dropout)
        self.decoder = Decoder(output_dim, hidden_dim, num_layers, dropout=dropout, use_attention=use_attention)
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.register_buffer("feat_mean", torch.zeros(vocab_size))
        self.register_buffer("feat_std", torch.ones(vocab_size))
        head_in = hidden_dim + vocab_size if len_input == "lstm_counts" else vocab_size
        self.length_head = nn.Linear(head_in, NUM_LEN_BINS)

    def set_feature_stats(self, examples):
        counts = torch.zeros(len(examples), self.vocab_size)
        for i, e in enumerate(examples):
            for t in e["token_ids"]:
                if t != self.pad_id:
                    counts[i, t] += 1
        logc = torch.log1p(counts)
        self.feat_mean.copy_(logc.mean(0))
        self.feat_std.copy_(logc.std(0).clamp(min=1.0))

    def forward(self, token_ids, lengths, target=None, max_len: int = 200,
                teacher_forcing: float = 0.5, stop_prior_gamma: float = 0.0):
        """If `target` is given, trains with teacher forcing up to T steps.
        Otherwise decodes autoregressively, stopping a sequence once its STOP
        probability crosses 0.5 (or at max_len). When stop_prior_gamma > 0 and
        decoding, the STOP logit at step t gets gamma * logit(P(L <= t+1)) added,
        where P comes from the binned length head: this suppresses STOP while
        the predicted length distribution says the window is not yet finished,
        and encourages it afterwards.
        Returns (logits (batch, T_out, output_dim), len_logits (batch, NUM_LEN_BINS)).
        """
        batch = token_ids.size(0)
        device = token_ids.device
        enc_outputs, h, c = self.encoder(token_ids, lengths)
        enc_mask = token_ids != self.pad_id if self.use_attention else None
        counts = torch.zeros(batch, self.vocab_size, device=device)
        valid = (token_ids != self.pad_id).float()
        counts.scatter_add_(1, token_ids, valid)
        scaled = (torch.log1p(counts) - self.feat_mean) / self.feat_std
        feats = scaled if self.len_input == "counts" else torch.cat([h[-1], scaled], dim=-1)
        len_logits = self.length_head(feats)

        step_input = torch.zeros(batch, 1, self.output_dim, device=device)
        outputs = []

        T = target.size(1) if target is not None else max_len
        use_prior = target is None and stop_prior_gamma > 0
        cdf = length_cdf(len_logits, T).clamp(1e-4, 1 - 1e-4) if use_prior else None
        done = torch.zeros(batch, dtype=torch.bool, device=device)

        for t in range(T):
            logits, h, c = self.decoder(step_input, h, c, enc_outputs, enc_mask)
            if use_prior:
                c_t = cdf[:, t]
                logits = logits.clone()
                logits[:, 0, -1] = logits[:, 0, -1] + stop_prior_gamma * torch.log(c_t / (1 - c_t))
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

        return torch.cat(outputs, dim=1), len_logits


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
