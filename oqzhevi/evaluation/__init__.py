"""Evaluation suite for OQZHEVI — IMPLEMENTED IN PHASE 7.

Will measure, honestly and reproducibly:
    - Bengali & English next-token loss/perplexity on held-out test data
    - text generation samples (with repetition/collapse detection)
    - train vs validation loss curves
    - checkpoint load/save round-trip
    - reproducibility (same seed -> same loss trajectory on CPU)
Results are reported only from real runs; randomly initialized, partially
trained, successfully trained, and instruction-tuned models are labelled
distinctly — never conflated.
"""

from __future__ import annotations

__all__: list[str] = []
