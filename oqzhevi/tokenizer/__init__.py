"""Tokenizer package for OQZHEVI — TRAINED IN PHASE 3.

Will contain:
    - trainer wrapper around Hugging Face `tokenizers` (BPE)
    - save/load of the project's own tokenizer.json
    - encode/decode helpers shared by training and inference
The tokenizer is trained on this project's own corpus; no pretrained
tokenizer is ever used as the OQZHEVI tokenizer.
"""

from __future__ import annotations

__all__: list[str] = []
