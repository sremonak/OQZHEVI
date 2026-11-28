"""Causal multi-head self-attention for OQZHEVI — implemented in Phase 2.

Every token may attend only to tokens at or before its own position
(causal mask), which makes training an autoregressive language model
valid. Weights are randomly initialized by the parent model; nothing here
loads pretrained values.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from oqzhevi.model.config import ModelConfig

__all__ = ["CausalSelfAttention"]


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with fused QKV projection.

    Layout follows GPT-2: one Linear produces Q, K, V at once
    (3 * n_embd), heads are split afterwards, and the output is projected
    back with `c_proj`.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal mask: token t attends to positions <= t.
        # Not part of the state_dict (persistent=False) — it is rebuilt
        # deterministically from the context length.
        mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
        self.register_buffer(
            "causal_mask", mask.view(1, 1, config.block_size, config.block_size),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        if T > self.causal_mask.shape[-1]:
            raise ValueError(
                f"Sequence length {T} exceeds block_size {self.causal_mask.shape[-1]}"
            )

        # Fused QKV: (B, T, C) -> three of (B, nh, T, hd)
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hd)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention with causal mask
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)      # (B, nh, T, T)
        att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        y = att @ v                                                      # (B, nh, T, hd)
        y = y.transpose(1, 2).contiguous().view(B, T, C)                 # merge heads
        return self.resid_dropout(self.c_proj(y))
