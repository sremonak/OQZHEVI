"""Tests for the Phase-3 data pipeline — CPU only, no network.

Unit tests for cleaning/dedup/splitting plus an offline end-to-end run of
scripts/prepare_dataset.py against local fixture sources.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from oqzhevi.data.pipeline import (
    assign_splits,
    classify_language,
    deduplicate,
    doc_fingerprint,
    language_stats,
    normalize_text,
    plausibility_reason,
    scrub_pii,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

EN_LONG = (
    "The quick brown fox jumps over the lazy dog. This English fixture paragraph is "
    "deliberately long enough to pass the plausibility filter for testing purposes."
)
BN_LONG = (
    "বাংলা ভাষার নিজস্ব লিপি ও সাহিত্য রয়েছে। এই অনুচ্ছেদটি পরীক্ষার জন্য যথেষ্ট দীর্ঘ, "
    "যাতে ডেটা পাইপলাইনের যাচাই সঠিকভাবে সম্পন্ন হয়। কবিতা ও গদ্য বাংলা সাহিত্যের প্রধান অংশ।"
)


# --------------------------------------------------------------------- #
# Unit tests
# --------------------------------------------------------------------- #
def test_normalize_collapses_and_strips() -> None:
    raw = "Hello\r\n\x00world\x07\n\n\n\nNext"
    out = normalize_text(raw)
    assert "\r" not in out and "\x00" not in out and "\x07" not in out
    assert "\n\n\n" not in out
    assert out.startswith("Hello")


def test_scrub_pii() -> None:
    text = "Contact me at john.doe@example.com or visit https://example.com/x or call +1 202-555-0143 now"
    out, n = scrub_pii(text)
    assert n >= 3
    assert "@" not in out.replace("[EMAIL]", "")
    assert "http" not in out.replace("[URL]", "")
    assert "202-555" not in out


def test_scrub_keeps_bengali_numerals() -> None:
    out, _ = scrub_pii("বছর ছিল ১৮৭০ সালে।")
    assert "১৮৭০" in out


def test_plausibility_reasons() -> None:
    assert plausibility_reason("short") == "too_short"
    # >=80 chars but almost no letters -> symbol soup
    assert plausibility_reason("@@@@ #### " * 9 + "hi") == "no_letters"
    assert plausibility_reason(EN_LONG) is None
    assert plausibility_reason("a" * 6_000_000) == "too_long"  # cap = 5 MB


def test_deduplicate_removes_global_duplicates() -> None:
    docs = [
        (EN_LONG, {"i": 0}),
        (EN_LONG, {"i": 1}),           # exact duplicate
        ("\n".join(EN_LONG.split()), {"i": 2}),  # whitespace-only difference
        (BN_LONG, {"i": 3}),
    ]
    kept, removed = deduplicate(docs)
    assert removed == 2
    assert len(kept) == 2


def test_language_classification() -> None:
    assert classify_language(BN_LONG) == "bn"
    assert classify_language(EN_LONG) == "en"
    stats = language_stats(BN_LONG + EN_LONG)
    assert stats["bengali_chars"] > 0 and stats["latin_chars"] > 0


def test_split_deterministic_and_nonempty() -> None:
    docs = [f"document number {i} " + ("word " * 30) for i in range(200)]
    fps = [doc_fingerprint(d) for d in docs]
    s1 = assign_splits(fps)
    s2 = assign_splits(list(reversed(fps)) and fps)  # same fingerprints -> same buckets
    assert s1 == s2
    assert len(s1["train"]) > 0 and len(s1["validation"]) > 0 and len(s1["test"]) > 0
    # partition: every index exactly once
    all_idx = sorted(s1["train"] + s1["validation"] + s1["test"])
    assert all_idx == list(range(200))


def test_split_no_index_in_two_splits() -> None:
    fps = [doc_fingerprint(f"doc {i} " + "padding words " * 20) for i in range(150)]
    splits = assign_splits(fps)
    seen: set = set()
    for name in ("train", "validation", "test"):
        for i in splits[name]:
            assert i not in seen, f"index {i} appears in two splits"
            seen.add(i)


def test_manifest_sources_have_licenses() -> None:
    manifest = json.loads((REPO_ROOT / "datasets" / "manifest.json").read_text("utf-8"))
    assert manifest["sources"], "at least one source must be registered"
    for src in manifest["sources"]:
        assert src.get("license"), f"source {src['id']} lacks a license record"
        assert src.get("resolved_sha") or src["type"] == "local"
        assert src.get("repo") or src["type"] == "local"


def test_manifest_statistics_are_null_or_measured_ints() -> None:
    """Statistics must be either null (unmeasured) or non-negative integers."""
    manifest = json.loads((REPO_ROOT / "datasets" / "manifest.json").read_text("utf-8"))
    stats = manifest["statistics"]
    for key in ("documents_total", "bytes_total", "tokens_total"):
        v = stats.get(key)
        assert v is None or (isinstance(v, int) and v >= 0), f"{key} = {v!r}"


# --------------------------------------------------------------------- #
# End-to-end offline run of scripts/prepare_dataset.py
# --------------------------------------------------------------------- #
@pytest.fixture()
def local_dataset(tmp_path: Path) -> dict:
    src_a = tmp_path / "srcA"
    src_a.mkdir()
    (src_a / "doc1.txt").write_text(EN_LONG, encoding="utf-8")
    (src_a / "doc2.txt").write_text(EN_LONG, encoding="utf-8")  # duplicate of doc1
    (src_a / "pii.txt").write_text(
        "Reach the author at writer@example.net for questions about this document body. "
        "Call +1 555 123 4567 between nine and five for further important details today.",
        encoding="utf-8",
    )
    (src_a / "garbage.txt").write_text("﻿\x00\x01\x02 !! ??? ", encoding="utf-8", errors="replace")

    src_b = tmp_path / "srcB"
    src_b.mkdir()
    chapters = [
        {"text": BN_LONG + " অতিরিক্ত বাক্য যোগ করা হয়েছে যাতে দৈর্ঘ্য যথেষ্ট হয়।"},
        {"text": BN_LONG},
        {"text": BN_LONG + " আরেকটি সম্পূর্ণ ভিন্ন অনুচ্ছেদ, যাতে পরীক্ষামূলকভাবে বিভিন্নতা আসে।"},
    ]
    (src_b / "chapters.json").write_text(json.dumps(chapters, ensure_ascii=False), encoding="utf-8")

    manifest = {
        "schema_version": "1.0",
        "status": "registered",
        "sources": [
            {"id": "fixture_en", "type": "local", "path": "srcA", "format": "text",
             "paths": ["*.txt"], "license": "MIT", "languages": ["en"],
             "resolved_sha": "fixture", "repo": "fixture/en"},
            {"id": "fixture_bn", "type": "local", "path": "srcB",
             "format": "json_array", "text_field": "text", "paths": ["chapters.json"],
             "license": "MIT", "languages": ["bn"],
             "resolved_sha": "fixture", "repo": "fixture/bn"},
        ],
        "statistics": {"tokens_total": None},
        "preprocessing_log": [],
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return {"root": tmp_path, "manifest": mpath}


def test_prepare_dataset_end_to_end_offline(local_dataset: dict) -> None:
    import prepare_dataset

    root: Path = local_dataset["root"]
    out_dir = root / "processed"
    rc = prepare_dataset.main([
        "--manifest", str(local_dataset["manifest"]),
        "--out", str(out_dir),
        "--raw-dir", str(root / "raw"),
        "--review-sample", str(root / "review.md"),
    ])
    assert rc == 0

    # Outputs exist
    for name in ("train.txt", "val.txt", "test.txt"):
        assert (out_dir / name).is_file(), name

    # Manifest updated with measured (non-null) statistics
    manifest = json.loads(local_dataset["manifest"].read_text("utf-8"))
    stats = manifest["statistics"]
    assert manifest["status"] == "prepared"
    assert isinstance(stats["documents_total"], int) and stats["documents_total"] > 0
    assert isinstance(stats["bytes_total"], int) and stats["bytes_total"] > 0
    assert stats["bengali_ratio"] > 0  # Bengali docs present and measured

    # Dedup: duplicate EN doc must appear exactly once across all splits
    combined = "".join((out_dir / n).read_text("utf-8") for n in
                       ("train.txt", "val.txt", "test.txt"))
    assert combined.count(EN_LONG) == 1

    # PII scrubbed from output
    assert "writer@example.net" not in combined
    assert "555 123 4567" not in combined

    # Corrupted record dropped
    assert manifest["statistics"]["rejected"].get("corrupted_null_bytes", 0) >= 1

    # Review sample generated
    assert (root / "review.md").is_file()
    assert "train" in (root / "review.md").read_text("utf-8")


def test_prepare_dataset_without_sources_fails_cleanly(tmp_path: Path) -> None:
    import prepare_dataset

    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps({"sources": []}), encoding="utf-8")
    rc = prepare_dataset.main([
        "--manifest", str(mpath),
        "--out", str(tmp_path / "out"),
        "--raw-dir", str(tmp_path / "raw"),
        "--review-sample", str(tmp_path / "review.md"),
    ])
    assert rc == 1
