"""Evaluation suite for OQZHEVI — IMPLEMENTED IN PHASE 7.

Measures, honestly and reproducibly, from real runs only:
    - held-out split loss/perplexity (overall + per-language bn/en/mixed)
    - text generation samples with repetition/collapse indicators
    - train vs validation loss curves (from the JSONL training log)
    - reproducibility (deterministic loss; seeded generation)
    - `model_status` labelling: random / partial / completed runs are
      never conflated.

Results are evaluation metrics of ONE checkpoint on this project's own
corpus — not a benchmark suite; no external baseline is compared.
"""

from __future__ import annotations

from oqzhevi.evaluation.metrics import (
    DEFAULT_PROMPTS,
    compute_loss,
    evaluate_split,
    extract_curves,
    generate_samples,
    model_status,
    perplexity,
    repetition_stats,
)

__all__ = [
    "DEFAULT_PROMPTS",
    "compute_loss",
    "evaluate_split",
    "extract_curves",
    "generate_samples",
    "model_status",
    "perplexity",
    "repetition_stats",
]
