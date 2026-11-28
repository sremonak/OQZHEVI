"""Decoder-only Transformer for OQZHEVI — IMPLEMENTED IN PHASE 2.

Phase 1 ships only this documented placeholder so the package layout and
imports are stable. Do NOT pretend this module contains a working model:
instantiating `OQZHEVIModel` before Phase 2 raises NotImplementedError.

Planned (Phase 2) contents:
    class OQZHEVIModel(nn.Module):
        - token + learned positional embeddings
        - N blocks of {causal self-attention, MLP, pre-LayerNorm, residuals}
        - final LayerNorm + tied/untied LM head
        - random initialization: normal(0, 0.02) — never a pretrained load
        - forward(idx, targets=None) -> logits, loss
        - generate(idx, max_new_tokens, temperature, top_k) for sampling
"""

from __future__ import annotations

from oqzhevi.model.config import ModelConfig

__all__ = ["OQZHEVIModel", "build_model"]


class OQZHEVIModel:
    """Placeholder — real nn.Module lands in Phase 2."""

    def __init__(self, config: ModelConfig) -> None:
        raise NotImplementedError(
            "OQZHEVIModel is not implemented yet (Phase 2). "
            "No model weights — trained or random — exist at this stage."
        )


def build_model(config: ModelConfig) -> OQZHEVIModel:
    """Factory that will build a randomly initialized model (Phase 2)."""
    return OQZHEVIModel(config)
