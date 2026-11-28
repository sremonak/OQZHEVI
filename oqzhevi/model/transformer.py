"""Decoder-only Transformer (GPT-style) for OQZHEVI — implemented in Phase 2.

Architecture
    token + learned positional embeddings
    -> N x { LayerNorm -> causal self-attention -> residual,
             LayerNorm -> MLP (4x GELU)        -> residual }
    -> final LayerNorm -> LM head (optionally tied to token embeddings)

Initialization
    GPT-2 style RANDOM initialization: normal(0, 0.02) for every Linear and
    Embedding, with attention output projections scaled by
    1/sqrt(2*n_layer). No pretrained weight file is ever referenced;
    `load_checkpoint` only restores checkpoints saved by THIS project.

Training status
    As of Phase 2 the architecture exists and is unit-tested, but the model
    has NOT been trained. Checkpoints/logs/benchmarks do not exist yet.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from oqzhevi.model.attention import CausalSelfAttention
from oqzhevi.model.config import ModelConfig
from oqzhevi.model.embeddings import InputEmbeddings

__all__ = ["FeedForward", "Block", "OQZHEVIModel", "build_model"]

PathLike = Union[str, Path]

CHECKPOINT_FORMAT_VERSION = 1


class FeedForward(nn.Module):
    """Position-wise MLP: n_embd -> 4*n_embd -> n_embd with GELU."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = 4 * config.n_embd
        self.fc_up = nn.Linear(config.n_embd, hidden, bias=config.bias)
        self.fc_down = nn.Linear(hidden, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc_down(F.gelu(self.fc_up(x))))


class Block(nn.Module):
    """Pre-LayerNorm transformer block (residual connections around attention & MLP)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class OQZHEVIModel(nn.Module):
    """Autoregressive decoder-only Transformer trained with next-token prediction."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                embeddings=InputEmbeddings(
                    vocab_size=config.vocab_size,
                    block_size=config.block_size,
                    n_embd=config.n_embd,
                    dropout=config.dropout,
                ),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: the output head reuses the token embedding matrix.
        if config.tie_word_embeddings:
            self.lm_head.weight = self.transformer.embeddings.token.emb.weight

        self.apply(self._init_weights)
        # GPT-2 style scaled init for attention output projections.
        scale = 0.02 / math.sqrt(2 * config.n_layer)
        for name, param in self.named_parameters():
            if name.endswith("attn.c_proj.weight"):
                nn.init.normal_(param, mean=0.0, std=scale)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ------------------------------------------------------------------ #
    # Forward / loss
    # ------------------------------------------------------------------ #
    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compute logits (B, T, vocab_size) and, if targets are given,
        the mean cross-entropy next-token loss."""
        B, T = idx.shape
        if T > self.config.block_size:
            raise ValueError(
                f"Sequence length {T} exceeds block_size {self.config.block_size}"
            )

        x = self.transformer.embeddings(idx)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            if targets.shape != idx.shape:
                raise ValueError(
                    f"targets shape {tuple(targets.shape)} != idx shape {tuple(idx.shape)}"
                )
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
        return logits, loss

    # ------------------------------------------------------------------ #
    # Autoregressive generation (temperature / top-k sampling)
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """Sample `max_new_tokens` tokens after `idx` (B, T).

        - temperature <= 0  -> greedy (always take the argmax)
        - temperature >  0  -> sample from softmax(logits / temperature)
        - top_k             -> keep only the k most likely tokens before sampling
        """
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be >= 0")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be > 0 when provided")
        self.eval()  # dropout must be off while sampling

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]  # last position only

            if temperature is None or temperature <= 0:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    k = min(top_k, logits.size(-1))
                    threshold = torch.topk(logits, k, dim=-1).values[:, [-1]]
                    logits = logits.masked_fill(logits < threshold, float("-inf"))
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, idx_next], dim=1)
        return idx

    # ------------------------------------------------------------------ #
    # Checkpoints (project artifacts only — never third-party weights)
    # ------------------------------------------------------------------ #
    def save_checkpoint(self, path: PathLike, **metadata: Any) -> None:
        """Save weights + config + metadata. Metadata must be picklable
        (prefer plain str/int/float/bool/dict values)."""
        payload: Dict[str, Any] = {
            "project": "OQZHEVI AI",
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "model_config": self.config.to_dict(),
            "model_state_dict": self.state_dict(),
            "metadata": metadata,
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, p)

    @classmethod
    def load_checkpoint(
        cls, path: PathLike, map_location: str = "cpu"
    ) -> Tuple["OQZHEVIModel", ModelConfig, Dict[str, Any]]:
        """Load a checkpoint saved by `save_checkpoint`.

        Returns (model, config, payload). Refuses checkpoints that do not
        come from this project (no hidden third-party weights).
        """
        payload = torch.load(path, map_location=map_location, weights_only=True)
        if not isinstance(payload, dict) or payload.get("project") != "OQZHEVI AI":
            raise ValueError(
                f"{path} is not an OQZHEVI checkpoint (project field missing/foreign)."
            )
        cfg = ModelConfig.from_dict(payload["model_config"])
        model = cls(cfg)
        model.load_state_dict(payload["model_state_dict"])
        return model, cfg, payload


def build_model(config: ModelConfig) -> OQZHEVIModel:
    """Build a randomly initialized OQZHEVI model from a config."""
    return OQZHEVIModel(config)
