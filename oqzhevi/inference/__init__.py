"""Inference for OQZHEVI — IMPLEMENTED IN PHASE 8.

Will contain:
    - checkpoint + tokenizer loading (project's own artifacts only)
    - temperature / top-k autoregressive sampling
    - command-line chat
    - optional lightweight FastAPI server
Honesty rule: if no trained checkpoint exists, every entry point must
report "model not trained yet" instead of falling back to any third-party
pretrained model.
"""

from __future__ import annotations

__all__: list[str] = []
