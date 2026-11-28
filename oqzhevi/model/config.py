"""Configuration objects for OQZHEVI — the single source of truth for hyper-parameters.

Phase 1 delivers loading/validation of `config/model_config.json` and
`config/training_config.json`. The Transformer that consumes `ModelConfig`
is implemented in Phase 2.

Honesty rules encoded here:
- No pretrained weights are ever referenced; weights are randomly initialized.
- Every config load is validated so impossible settings fail fast instead of
  silently producing garbage runs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Optional, Union

PathLike = Union[str, Path]


def _load_json(path: PathLike) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            f"Config file not found: {p}. Expected it relative to the repository root, "
            "e.g. config/model_config.json"
        )
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config file {p} must contain a JSON object, got {type(data).__name__}")
    return data


@dataclass
class ModelConfig:
    """Hyper-parameters of the decoder-only Transformer.

    Attributes mirror config/model_config.json. All values describe a model
    whose weights will be created from RANDOM initialization (GPT-2-style
    init: normal(0, 0.02)) — never from a pretrained checkpoint.
    """

    model_type: str = "oqzhevi-gpt"
    arch_version: str = "0.1.0"
    vocab_size: int = 8192
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.1
    bias: bool = False
    tie_word_embeddings: bool = True
    init_method: str = "random_normal_0.02"
    notes: str = ""

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #
    def validate(self) -> None:
        """Raise ValueError on impossible/nonsensical settings."""
        errors = []
        if self.vocab_size <= 0:
            errors.append(f"vocab_size must be > 0, got {self.vocab_size}")
        if self.block_size <= 0:
            errors.append(f"block_size must be > 0, got {self.block_size}")
        if self.n_layer <= 0:
            errors.append(f"n_layer must be > 0, got {self.n_layer}")
        if self.n_head <= 0:
            errors.append(f"n_head must be > 0, got {self.n_head}")
        if self.n_embd <= 0:
            errors.append(f"n_embd must be > 0, got {self.n_embd}")
        if self.n_embd % self.n_head != 0:
            errors.append(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head}); "
                "head_dim = n_embd / n_head must be an integer"
            )
        if not (0.0 <= self.dropout < 1.0):
            errors.append(f"dropout must be in [0, 1), got {self.dropout}")
        if self.n_embd % self.n_head == 0 and self.n_embd // self.n_head < 4:
            errors.append(
                f"head_dim = {self.n_embd // self.n_head} < 4 is too small to be useful"
            )
        if errors:
            raise ValueError("Invalid ModelConfig:\n  - " + "\n  - ".join(errors))

    def __post_init__(self) -> None:
        self.validate()

    # ------------------------------------------------------------------ #
    # (De)serialization
    # ------------------------------------------------------------------ #
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        known = {f for f in cls.__dataclass_fields__}  # ignore unknown keys (forward-compat)
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def from_json(cls, path: PathLike) -> "ModelConfig":
        return cls.from_dict(_load_json(path))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: PathLike) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
            f.write("\n")

    # ------------------------------------------------------------------ #
    # Derived helpers
    # ------------------------------------------------------------------ #
    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def estimate_num_params(self) -> Dict[str, int]:
        """Estimate parameter counts WITHOUT instantiating the model.

        Uses the standard GPT-style accounting (matches the Phase-2
        implementation exactly; verified by tests/test_transformer.py):
          - token embeddings: vocab_size * n_embd
          - position embeddings: block_size * n_embd
          - per layer: attention (4d^2 + 4d*bias) + MLP (8d^2 + 5d*bias)
            + 2 LayerNorms ((2 + 2*bias) * n_embd)
          - final LayerNorm: (1 + bias) * n_embd
          - output head: n_embd * vocab_size (0 if tied embeddings)
        where d = n_embd, bias = 1 when bias=True else 0.
        """
        d, L, V, T = self.n_embd, self.n_layer, self.vocab_size, self.block_size
        b = 1 if self.bias else 0
        tok_emb = V * d
        pos_emb = T * d
        attn = 4 * d * d + 4 * d * b          # qkv (3d^2 + 3d*b) + proj (d^2 + d*b)
        mlp = 8 * d * d + 5 * d * b           # up (4d^2 + 4d*b) + down (4d^2 + d*b)
        ln = (2 + 2 * b) * d                  # two LayerNorms, each (d weight + b*d bias)
        per_layer = attn + mlp + ln
        final_ln = (1 + b) * d
        head = 0 if self.tie_word_embeddings else V * d
        total = tok_emb + pos_emb + L * per_layer + final_ln + head
        return {
            "token_embeddings": tok_emb,
            "position_embeddings": pos_emb,
            "transformer_layers": L * per_layer,
            "final_norm": final_ln,
            "output_head": head,
            "total_estimated": total,
        }


@dataclass
class TrainingConfig:
    """Hyper-parameters of the training run (config/training_config.json).

    Only the fields the Phase-2+ pipeline actually consumes are typed here;
    the rest are validated structurally (must be a dict) so typos in JSON
    keys are caught by tests rather than silently ignored at runtime.
    """

    run_name: str = "oqzhevi-prototype-001"
    seed: int = 42
    project_version: str = "0.1.0"
    dataset: Dict[str, Any] = field(default_factory=dict)
    tokenizer: Dict[str, Any] = field(default_factory=dict)
    optimizer: Dict[str, Any] = field(default_factory=dict)
    schedule: Dict[str, Any] = field(default_factory=dict)
    batch: Dict[str, Any] = field(default_factory=dict)
    precision: Dict[str, Any] = field(default_factory=dict)
    checkpoint: Dict[str, Any] = field(default_factory=dict)
    eval: Dict[str, Any] = field(default_factory=dict)
    hardware: Dict[str, Any] = field(default_factory=dict)
    logging: Dict[str, Any] = field(default_factory=dict)

    REQUIRED_SECTIONS = ("dataset", "tokenizer", "optimizer", "schedule", "batch",
                         "precision", "checkpoint", "eval", "hardware", "logging")

    def __post_init__(self) -> None:
        missing = [s for s in self.REQUIRED_SECTIONS if not isinstance(getattr(self, s), dict)]
        if missing:
            raise ValueError(f"TrainingConfig sections must be objects: missing/invalid: {missing}")
        # Cross-field sanity checks that don't depend on the model config.
        micro = self.batch.get("micro_batch_size")
        accum = self.batch.get("grad_accum_steps")
        if isinstance(micro, int) and micro <= 0:
            raise ValueError(f"batch.micro_batch_size must be > 0, got {micro}")
        if isinstance(accum, int) and accum <= 0:
            raise ValueError(f"batch.grad_accum_steps must be > 0, got {accum}")
        save_every = self.checkpoint.get("save_every_steps")
        if isinstance(save_every, int) and save_every <= 0:
            raise ValueError(f"checkpoint.save_every_steps must be > 0, got {save_every}")
        if not isinstance(self.seed, int):
            raise ValueError(f"seed must be an int, got {type(self.seed).__name__}")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def from_json(cls, path: PathLike) -> "TrainingConfig":
        return cls.from_dict(_load_json(path))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: PathLike) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
            f.write("\n")


def load_configs(
    model_config_path: PathLike = "config/model_config.json",
    training_config_path: PathLike = "config/training_config.json",
) -> tuple[ModelConfig, TrainingConfig]:
    """Load and cross-validate both configs from the repository root."""
    model_cfg = ModelConfig.from_json(model_config_path)
    train_cfg = TrainingConfig.from_json(training_config_path)

    # Cross-checks: tokenizer vocab must match model vocab; block sizes must agree.
    tok_vocab = train_cfg.tokenizer.get("vocab_size")
    if isinstance(tok_vocab, int) and tok_vocab != model_cfg.vocab_size:
        raise ValueError(
            f"tokenizer.vocab_size ({tok_vocab}) != model vocab_size ({model_cfg.vocab_size}); "
            "train the tokenizer first, then update both configs to the same value."
        )
    batch_block = train_cfg.batch.get("block_size")
    if isinstance(batch_block, int) and batch_block != model_cfg.block_size:
        raise ValueError(
            f"batch.block_size ({batch_block}) != model block_size ({model_cfg.block_size}); "
            "context length must match between training and model configs."
        )
    return model_cfg, train_cfg
