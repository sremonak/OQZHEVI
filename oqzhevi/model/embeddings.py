"""Embedding layers for OQZHEVI — implemented in Phase 2.

Learned token embeddings plus learned positional embeddings (GPT-2 style).
Both are trained from random initialization like every other parameter.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["TokenEmbedding", "PositionalEmbedding", "InputEmbeddings"]


class TokenEmbedding(nn.Module):
    """Maps token ids (...,) to vectors (..., n_embd)."""

    def __init__(self, vocab_size: int, n_embd: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, n_embd)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.emb(idx)


class PositionalEmbedding(nn.Module):
    """Learned positional embeddings for positions 0 .. block_size-1."""

    def __init__(self, block_size: int, n_embd: int) -> None:
        super().__init__()
        self.block_size = block_size
        self.emb = nn.Embedding(block_size, n_embd)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return self.emb(positions)


class InputEmbeddings(nn.Module):
    """Token + positional embeddings, followed by dropout."""

    def __init__(self, vocab_size: int, block_size: int, n_embd: int, dropout: float) -> None:
        super().__init__()
        self.block_size = block_size
        self.token = TokenEmbedding(vocab_size, n_embd)
        self.position = PositionalEmbedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError(
                f"Sequence length {T} exceeds block_size {self.block_size}"
            )
        positions = torch.arange(T, device=idx.device)
        return self.drop(self.token(idx) + self.position(positions))
