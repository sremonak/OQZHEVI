"""Inference for OQZHEVI — IMPLEMENTED IN PHASE 8.

- `load_for_inference` — project checkpoints only (never third-party)
- `inference_status` — honest availability / `model_status` probe
- `complete` — seeded temperature/top-k autoregressive sampling
- `scripts/generate.py` — one-shot prompt + interactive CLI chat

Honesty rule: if no trained checkpoint exists, every entry point
reports "model not trained yet" instead of falling back to any
third-party pretrained model.
"""

from __future__ import annotations

from oqzhevi.inference.engine import (
    InferenceEngine,
    complete,
    format_prompt,
    inference_status,
    load_for_inference,
    resolve_checkpoint,
)

__all__ = [
    "InferenceEngine",
    "complete",
    "format_prompt",
    "inference_status",
    "load_for_inference",
    "resolve_checkpoint",
]
