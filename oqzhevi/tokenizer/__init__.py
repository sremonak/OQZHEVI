"""Project tokenizer wrapper — implemented in Phase 3.

Wraps a Hugging Face `tokenizers` byte-level BPE file trained on the
OQZHEVI corpus (config/tokenizer.json). No pretrained tokenizer is ever
used as the OQZHEVI tokenizer.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Union

from tokenizers import Tokenizer

__all__ = ["OqzheviTokenizer"]

PathLike = Union[str, Path]


class OqzheviTokenizer:
    """Load/encode/decode with the project's own trained tokenizer."""

    def __init__(self, tokenizer: Tokenizer, source_path: str = "") -> None:
        self._tok = tokenizer
        self.source_path = source_path
        self.eos_token = "<eos>"
        eos_id = tokenizer.token_to_id(self.eos_token)
        if eos_id is None:
            raise ValueError(
                f"tokenizer at {source_path or '<memory>'!r} lacks the "
                f"{self.eos_token!r} special token — not an OQZHEVI tokenizer"
            )
        self.eos_id = eos_id

    # ------------------------------------------------------------------ #
    @classmethod
    def from_file(cls, path: PathLike) -> "OqzheviTokenizer":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(
                f"tokenizer not found: {p} — train it with scripts/train_tokenizer.py"
            )
        return cls(Tokenizer.from_file(str(p)), source_path=str(p))

    def save(self, path: PathLike) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(p))

    # ------------------------------------------------------------------ #
    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def encode(self, text: str, add_eos: bool = False) -> List[int]:
        ids = self._tok.encode(text, add_special_tokens=False).ids
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def roundtrip_ok(self, text: str) -> bool:
        return self.decode(self.encode(text)) == text
