"""Causal self-attention for OQZHEVI — IMPLEMENTED IN PHASE 2.

Planned (Phase 2):
    class CausalSelfAttention(nn.Module):
        - multi-head scaled dot-product attention
        - causal mask so token t can only attend to positions <= t
        - optional dropout on attention weights
        - qkv projection fused into one Linear for efficiency
"""

from __future__ import annotations

__all__ = ["CausalSelfAttention"]


class CausalSelfAttention:
    """Placeholder — real nn.Module lands in Phase 2."""

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError("CausalSelfAttention is not implemented yet (Phase 2).")
