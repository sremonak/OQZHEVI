"""Data pipeline package for OQZHEVI — implemented in Phase 3.

`pipeline` provides cleaning/dedup/split utilities (stdlib-only).
Datasets are registered with license metadata in datasets/manifest.json.
"""

from oqzhevi.data.pipeline import (
    assign_splits,
    classify_language,
    deduplicate,
    doc_fingerprint,
    iter_text_documents,
    language_stats,
    normalize_text,
    plausibility_reason,
    scrub_pii,
)

__all__ = [
    "assign_splits",
    "classify_language",
    "deduplicate",
    "doc_fingerprint",
    "iter_text_documents",
    "language_stats",
    "normalize_text",
    "plausibility_reason",
    "scrub_pii",
]
