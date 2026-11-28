"""Text cleaning, deduplication, language stats, and leak-free splitting.

Phase 3 implementation. All functions are pure/stdlib-only so they run on
CPU anywhere (local, Colab, Kaggle, CI) and are unit-tested offline.

Honesty rules encoded here:
- Documents are deduplicated GLOBALLY before splitting, so identical text
  can never appear in two splits (no leakage).
- Language statistics are measured (character counts), never guessed.
- PII-looking patterns (emails, URLs, long phone-like digit runs) are
  scrubbed; corrupted records are dropped with counted reasons.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

__all__ = [
    "normalize_text",
    "scrub_pii",
    "plausibility_reason",
    "doc_fingerprint",
    "deduplicate",
    "language_stats",
    "classify_language",
    "assign_splits",
    "iter_text_documents",
    "MIN_DOC_CHARS",
    "MAX_DOC_CHARS",
]

MIN_DOC_CHARS = 80
MAX_DOC_CHARS = 5_000_000  # per-document cap; large PG books (~4.3 MB) stay whole

_BENGALI_START, _BENGALI_END = 0x0980, 0x09FF  # ঀ-৿
_LATIN_RE = re.compile(r"[A-Za-z]")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+")
_PHONE_RE = re.compile(r"(?<![\d০-৯])\+?\d(?:[\s().-]*\d){7,}(?![\d০-৯])")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Unicode NFC, fix newlines, drop control chars, collapse 3+ blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)
    text = _CONTROL_RE.sub("", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def scrub_pii(text: str) -> Tuple[str, int]:
    """Remove PII-looking patterns. Returns (scrubbed_text, replacements)."""
    n = 0

    def _rep(pattern: re.Pattern, replacement: str, s: str) -> str:
        nonlocal n
        s, k = pattern.subn(replacement, s)
        n += k
        return s

    text = _rep(_URL_RE, "[URL]", text)
    text = _rep(_EMAIL_RE, "[EMAIL]", text)
    text = _rep(_PHONE_RE, "[PHONE]", text)
    return text, n


def plausibility_reason(text: str) -> Optional[str]:
    """Return None if the document is usable, else a short drop reason."""
    if len(text) < MIN_DOC_CHARS:
        return "too_short"
    if len(text) > MAX_DOC_CHARS:
        return "too_long"
    if text.count("\ufffd") > max(3, len(text) // 50):
        return "corrupted_replacement_chars"
    if text.count("\x00") > 0:
        return "corrupted_null_bytes"
    # Must contain actual letters (Bengali or Latin) — skip symbol soup.
    letters = sum(1 for ch in text if ch.isalpha())
    if letters < MIN_DOC_CHARS // 4:
        return "no_letters"
    return None


def doc_fingerprint(text: str) -> str:
    """Content fingerprint used for deduplication and split assignment."""
    collapsed = " ".join(text.split())
    return hashlib.sha1(collapsed.encode("utf-8")).hexdigest()


def deduplicate(docs: Iterable[Tuple[str, dict]]) -> Tuple[List[Tuple[str, dict]], int]:
    """Drop documents whose normalized content was already seen.

    `docs` yields (text, meta). Returns (kept, duplicates_removed).
    Global dedup runs BEFORE splitting -> no duplicated content across splits.
    """
    seen = set()
    kept: List[Tuple[str, dict]] = []
    removed = 0
    for text, meta in docs:
        key = doc_fingerprint(text)
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        kept.append((text, meta))
    return kept, removed


def language_stats(text: str) -> Dict[str, int]:
    """Count Bengali-script and Latin letters (measured, never guessed)."""
    bn = sum(1 for ch in text if _BENGALI_START <= ord(ch) <= _BENGALI_END)
    latin = len(_LATIN_RE.findall(text))
    return {"bengali_chars": bn, "latin_chars": latin, "total_chars": len(text)}


def classify_language(text: str) -> str:
    """Classify a document as 'bn', 'en', or 'mixed' from script counts."""
    stats = language_stats(text)
    bn, latin = stats["bengali_chars"], stats["latin_chars"]
    if bn == 0 and latin == 0:
        return "other"
    if bn == 0:
        return "en"
    if latin == 0:
        return "bn"
    ratio = bn / (bn + latin)
    if ratio > 0.7:
        return "bn"
    if ratio < 0.3:
        return "en"
    return "mixed"


def assign_splits(
    fingerprints: List[str],
    train_pct: int = 90,
    val_pct: int = 5,
) -> Dict[str, List[int]]:
    """Deterministically assign document indices to train/val/test.

    Assignment = sha1 fingerprint bucket (0..99). Deterministic: the same
    content always lands in the same split, and because dedup ran first,
    no content exists in two splits. Guarantees >=1 document in val and
    test by moving the first (index-order) train documents if a split
    would otherwise be empty.
    """
    if train_pct + val_pct >= 100:
        raise ValueError("train_pct + val_pct must be < 100 to leave room for test")
    splits = {"train": [], "validation": [], "test": []}
    for i, fp in enumerate(fingerprints):
        bucket = int(fp[:8], 16) % 100
        if bucket < train_pct:
            splits["train"].append(i)
        elif bucket < train_pct + val_pct:
            splits["validation"].append(i)
        else:
            splits["test"].append(i)
    # Guarantee non-empty validation/test with deterministic fallback.
    for name, cutoff in (("validation", train_pct + val_pct), ("test", 100)):
        if not splits[name] and len(fingerprints) >= 3:
            if not splits["train"]:
                raise ValueError("cannot build splits: no documents assigned to train")
            moved = splits["train"].pop()
            splits[name].append(moved)
    for name in splits:
        splits[name].sort()
    return splits


def iter_text_documents(path: Path) -> Iterator[Tuple[str, dict]]:
    """Yield (text, meta) with one document per file under `path`.

    A document == one file here (books stay whole), which keeps the
    train/val/test split at document granularity.
    """
    for file in sorted(path.rglob("*")):
        if not file.is_file() or file.suffix.lower() not in {".txt", ".md"}:
            continue
        raw = file.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            yield "", {"source_file": str(file), "drop_reason": "corrupted_encoding"}
            continue
        yield text, {"source_file": str(file)}
