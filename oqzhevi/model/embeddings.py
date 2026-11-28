"""Embedding layers for OQZHEVI — IMPLEMENTED IN PHASE 2.

Planned (Phase 2):
    class TokenEmbedding(nn.Module):   # nn.Embedding(vocab_size, n_embd)
    class PositionalEmbedding(nn.Module):  # learned nn.Embedding(block_size, n_embd)
    class InputEmbeddings(nn.Module):  # token + position, then dropout
"""

from __future__ import annotations

__all__ = ["TokenEmbedding", "PositionalEmbedding", "InputEmbeddings"]


class TokenEmbedding:
    """Placeholder — real nn.Module lands in Phase 2."""

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError("TokenEmbedding is not implemented yet (Phase 2).")


class PositionalEmbedding:
    """Placeholder — real nn.Module lands in Phase 2."""

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError("PositionalEmbedding is not implemented yet (Phase 2).")


class InputEmbeddings:
    """Placeholder — real nn.Module lands in Phase 2."""

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError("InputEmbeddings is not implemented yet (Phase 2).")
