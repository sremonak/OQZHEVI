"""Inference engine — implemented in Phase 8.

Loads ONLY this project's own checkpoints (never third-party weights)
and produces seeded autoregressive continuations. Every entry point
exposes `inference_status` / `model_status` so callers must confront
what they are talking to: a completed, partial, or non-existent model.

Honesty rule: if no checkpoint exists, every function reports
"model not trained yet" style reasons — there is no hidden fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from oqzhevi.evaluation import model_status
from oqzhevi.model.transformer import OQZHEVIModel
from oqzhevi.tokenizer import OqzheviTokenizer

__all__ = [
    "InferenceEngine",
    "resolve_checkpoint",
    "inference_status",
    "load_for_inference",
    "format_prompt",
    "complete",
]

DEFAULT_CKPT = Path("artifacts/checkpoints")
DEFAULT_TOKENIZER = Path("config/tokenizer.json")
_QA_TEMPLATE = "User: {prompt}\nAssistant:"


def resolve_checkpoint(path: Path | str) -> Path:
    """Accept a file, or a directory containing checkpoint_latest.pt."""
    p = Path(path)
    if p.is_dir():
        return p / "checkpoint_latest.pt"
    return p


def inference_status(
    checkpoint: Path | str,
    schedule_max: Optional[int] = None,
) -> Dict[str, Any]:
    """Cheap, honest availability check — never raises, never lies."""
    ckpt = resolve_checkpoint(checkpoint)
    if not ckpt.is_file():
        return {
            "available": False,
            "checkpoint": str(ckpt),
            "reason": f"checkpoint not found: {ckpt} — MODEL NOT TRAINED "
                      "YET on this machine (no third-party fallback exists)",
            "model_status": "not_a_trained_model",
            "step": None,
            "data_label": None,
        }
    try:
        _, _, payload = OQZHEVIModel.load_checkpoint(ckpt, map_location="cpu")
    except Exception as exc:  # corrupt/foreign file — still honest
        return {
            "available": False,
            "checkpoint": str(ckpt),
            "reason": f"checkpoint unreadable: {exc}",
            "model_status": "not_a_trained_model",
            "step": None,
            "data_label": None,
        }
    meta = payload.get("metadata", {})
    step = int(meta.get("step", 0))
    label = str(meta.get("data_label", "unspecified"))
    if schedule_max is None:
        schedule_max = _config_schedule_max()
    status = model_status(label, step, schedule_max or 0)
    return {
        "available": status != "not_a_trained_model",
        "checkpoint": str(ckpt),
        "reason": None if status != "not_a_trained_model" else
                  f"checkpoint exists but data_label={label!r} is not a "
                  "trained run",
        "model_status": status,
        "step": step,
        "data_label": label,
        "train_loss_at_save": meta.get("train_loss"),
        "precision": meta.get("precision"),
        "format_version": payload.get("format_version"),
    }


def _config_schedule_max() -> Optional[int]:
    try:
        from oqzhevi.model.config import load_configs
        _, cfg = load_configs("config/model_config.json",
                              "config/training_config.json")
        return int(cfg.schedule["max_steps"])
    except Exception:
        return None


@dataclass
class InferenceEngine:
    """Loaded project checkpoint ready for text completion."""

    model: OQZHEVIModel
    tokenizer: OqzheviTokenizer
    checkpoint: Path
    metadata: Dict[str, Any]
    model_status: str
    device: str = "cpu"
    block_size: int = 256
    prompt_style: str = "none"  # "none" | "qa"
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def header(self) -> Dict[str, Any]:
        """What every CLI/notebook must show before any output text."""
        return {
            "checkpoint": str(self.checkpoint),
            "step": self.metadata.get("step"),
            "data_label": self.metadata.get("data_label"),
            "model_status": self.model_status,
            "model_parameters": self.metadata.get("model_parameters"),
            "block_size": self.block_size,
            "device": self.device,
            "honesty": (
                "Experimental model trained on this project's own corpus "
                "only; continuations can be incoherent. Not a benchmark, "
                "not a commercial assistant, and NO third-party pretrained "
                "model is involved."
            ),
        }


def load_for_inference(
    checkpoint: Path | str,
    device: str = "auto",
    tokenizer_path: Path | str = DEFAULT_TOKENIZER,
    prompt_style: str = "none",
) -> InferenceEngine:
    """Load a project checkpoint for generation.

    Raises FileNotFoundError with an honest message when nothing trained
    exists — callers must surface it, not hide it.
    """
    if prompt_style not in {"none", "qa"}:
        raise ValueError(f"unknown prompt_style {prompt_style!r}")
    ckpt = resolve_checkpoint(checkpoint)
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"MODEL NOT TRAINED YET: no checkpoint found at '{ckpt}'. "
            "No third-party model will be used as a fallback."
        )
    tok_p = Path(tokenizer_path)
    if not tok_p.is_file():
        raise FileNotFoundError(
            f"tokenizer not found: {tok_p} — run scripts/train_tokenizer.py "
            "or re-clone the repository"
        )

    model, cfg, payload = OQZHEVIModel.load_checkpoint(ckpt,
                                                       map_location="cpu")
    meta = dict(payload.get("metadata", {}))
    status = model_status(str(meta.get("data_label", "unspecified")),
                          int(meta.get("step", 0)),
                          _config_schedule_max() or 0)
    meta["model_parameters"] = sum(p.numel() for p in model.parameters())

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    tokenizer = OqzheviTokenizer.from_file(tok_p)
    return InferenceEngine(
        model=model, tokenizer=tokenizer, checkpoint=ckpt, metadata=meta,
        model_status=status, device=device, block_size=cfg.block_size,
        prompt_style=prompt_style,
        extra={"format_version": payload.get("format_version")},
    )


def format_prompt(prompt: str, style: str = "none") -> str:
    """none = raw continuation; qa = simple question/answer framing."""
    if style == "qa":
        return _QA_TEMPLATE.format(prompt=prompt)
    return prompt


@torch.no_grad()
def complete(
    engine: InferenceEngine,
    prompt: str,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_k: int = 40,
    seed: int = 42,
    apply_template: bool = True,
) -> Dict[str, Any]:
    """Seeded completion of `prompt`; returns generated text + provenance.

    Identical (engine, prompt, seed, params) => identical text.
    """
    if not prompt.strip():
        raise ValueError("prompt is empty")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be > 0")
    formatted = format_prompt(prompt, engine.prompt_style) \
        if apply_template else prompt
    torch.manual_seed(seed)
    ids = engine.tokenizer.encode(formatted)
    x = torch.tensor([ids], dtype=torch.long, device=engine.device)
    out = engine.model.generate(x, max_new_tokens=max_new_tokens,
                                temperature=temperature, top_k=top_k)
    new_ids = out[0, len(ids):].tolist()
    text = engine.tokenizer.decode(new_ids)
    return {
        "prompt": prompt,
        "formatted_prompt": formatted,
        "text": text,
        "new_tokens": len(new_ids),
        "seed": seed,
        "model_status": engine.model_status,
        "checkpoint": str(engine.checkpoint),
        "step": engine.metadata.get("step"),
    }
