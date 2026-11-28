"""Data pipeline for OQZHEVI — IMPLEMENTED IN PHASE 3.

Will contain:
    - dataset loading from the manifests in datasets/
    - deduplication, corrupted-record removal, PII scrubbing
    - leak-free train/validation/test splitting (split by document, not line)
    - packing text into fixed-length (block_size) token arrays
    - a small manually reviewable sample export
Every source's license, version, and preprocessing steps must be recorded
in datasets/manifest.json before the data is used.
"""

from __future__ import annotations

__all__: list[str] = []
