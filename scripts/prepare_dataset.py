#!/usr/bin/env python3
"""Prepare the OQZHEVI training dataset (Phase 3 implementation).

For every source registered in datasets/manifest.json this script:
  1. downloads it (GitHub tarball / single file via the GitHub API — the
     only network hosts used; raw.githubusercontent is never required),
  2. extracts text documents (txt files, zip archives, or JSON arrays),
  3. normalizes + scrubs PII + drops corrupted/too-short records,
  4. deduplicates GLOBALLY (no content can appear in two splits),
  5. splits train/validation/test by content fingerprint (leak-free),
  6. writes datasets/processed/{train,val,test}.txt and a human-readable
     review sample,
  7. updates the manifest with REAL measured statistics (never guesses).

Usage:
    python scripts/prepare_dataset.py
    python scripts/prepare_dataset.py --manifest path/to/manifest.json --out dir
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import io
import json
import sys
import tarfile
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oqzhevi.data.pipeline import (  # noqa: E402
    assign_splits,
    classify_language,
    deduplicate,
    doc_fingerprint,
    language_stats,
    normalize_text,
    plausibility_reason,
    scrub_pii,
)

MAX_FILE_BYTES = 10 * 1024 * 1024       # per extracted text file
MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024  # per archive/file download
TEXT_SUFFIXES = {".txt", ".md"}
USER_AGENT = "OQZHEVI-dataset-prep/0.1 (open research; contact via GitHub)"


# --------------------------------------------------------------------- #
# Downloaders (github.com / api.github.com / codeload.github.com only)
# --------------------------------------------------------------------- #
def _http_get(url: str, accept: Optional[str] = None) -> bytes:
    import os

    headers = {"User-Agent": USER_AGENT}
    if accept:
        headers["Accept"] = accept
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_DOWNLOAD_BYTES:
                raise RuntimeError(f"download too large (> {MAX_DOWNLOAD_BYTES} bytes): {url}")
            chunks.append(chunk)
    return b"".join(chunks)


def _download_github_tarball(repo: str, ref: str, raw_path: Path) -> bytes:
    if raw_path.exists() and raw_path.stat().st_size > 0:
        return raw_path.read_bytes()
    url = f"https://codeload.github.com/{repo}/tar.gz/{ref}"
    data = _http_get(url)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(data)
    return data


def _download_github_file(repo: str, ref: str, path: str, raw_path: Path) -> bytes:
    if raw_path.exists() and raw_path.stat().st_size > 0:
        return raw_path.read_bytes()
    url = f"https://api.github.com/repos/{repo}/contents/{path}?ref={ref}"
    data = _http_get(url, accept="application/vnd.github.raw")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(data)
    return data


# --------------------------------------------------------------------- #
# Extraction per source format
# --------------------------------------------------------------------- #
def _match(name: str, patterns: List[str]) -> bool:
    base = Path(name).name
    return any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(base, p) for p in patterns)


def _extract_from_tarball(data: bytes, patterns: List[str]) -> List[Tuple[str, bytes]]:
    out = []
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            # codeload tarballs prefix every path with '{repo}-{sha}/';
            # match both the original and the repo-relative path.
            rel = member.name.split("/", 1)[1] if "/" in member.name else member.name
            if not (_match(member.name, patterns) or _match(rel, patterns)):
                continue
            if member.size > MAX_FILE_BYTES:
                continue
            fh = tar.extractfile(member)
            if fh is None:
                continue
            out.append((rel, fh.read()))
    return out


def _extract_from_zip(data: bytes, patterns: List[str]) -> List[Tuple[str, bytes]]:
    out = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            if info.is_dir() or info.file_size > MAX_FILE_BYTES:
                continue
            if not _match(info.filename, patterns):
                continue
            out.append((info.filename, zf.read(info)))
    return out


def _docs_from_json(data: bytes, text_field: str, meta: dict) -> List[Tuple[str, dict]]:
    payload = json.loads(data.decode("utf-8"))
    if not isinstance(payload, list):
        raise ValueError("json_array sources must contain a JSON array at the top level")
    docs = []
    for i, item in enumerate(payload):
        if isinstance(item, dict) and isinstance(item.get(text_field), str):
            docs.append((item[text_field], {**meta, "json_index": i}))
    return docs


def _decode_blob(blob: bytes) -> tuple:
    """UTF-8 first, cp1252 fallback (older PG files use Latin-1 quotes).

    Returns (text_or_None, used_fallback). None means undecodable even as
    cp1252 (never happens for bytes, but kept for safety) -> caller counts it.
    """
    try:
        return blob.decode("utf-8"), False
    except UnicodeDecodeError:
        try:
            return blob.decode("cp1252"), True
        except UnicodeDecodeError:
            return None, False


def _strip_gutenberg_boilerplate(text: str) -> str:
    """Remove Project Gutenberg header/footer when markers are present."""
    lines = text.split("\n")
    start = end = None
    for i, line in enumerate(lines):
        if line.startswith("*** START") and "GUTENBERG" in line.upper():
            start = i + 1
        elif line.startswith("*** END") and "GUTENBERG" in line.upper():
            end = i
            break
    if start is not None and end is not None and end > start:
        return "\n".join(lines[start:end])
    return text


def collect_source_documents(source: Dict[str, Any], raw_dir: Path) -> List[Tuple[str, dict]]:
    """Download (or read locally) one manifest source -> list of (text, meta)."""
    sid = source["id"]
    stype = source["type"]
    fmt = source.get("format", "text")
    patterns = source.get("paths", ["*.txt"])
    base_meta = {"source_id": sid, "source_repo": source.get("repo", sid),
                 "license": source.get("license", "UNKNOWN")}

    if stype == "local":
        root = Path(source["path"])
        if not root.is_absolute():
            root = (raw_dir.parent / root).resolve()
        files: List[Tuple[str, bytes]] = []
        for f in sorted(root.rglob("*")):
            if f.is_file() and _match(str(f.relative_to(root)), patterns):
                files.append((str(f.relative_to(root)), f.read_bytes()[:MAX_FILE_BYTES]))
        blobs = files
        downloaded_sha = None
    elif stype == "github_tarball":
        archive = raw_dir / f"{sid}.tar.gz"
        data = _download_github_tarball(source["repo"], source.get("ref", "HEAD"), archive)
        downloaded_sha = hashlib.sha256(data).hexdigest()
        blobs = _extract_from_tarball(data, patterns)
    elif stype == "github_file":
        fname = raw_dir / f"{sid}_{Path(patterns[0]).name}"
        data = _download_github_file(
            source["repo"], source.get("ref", "HEAD"), source["paths"][0], fname
        )
        downloaded_sha = hashlib.sha256(data).hexdigest()
        blobs = [(source["paths"][0], data)]
    else:
        raise ValueError(f"source {sid}: unknown type {stype!r}")

    docs: List[Tuple[str, dict]] = []
    decode_fallbacks = 0
    for name, blob in blobs:
        if fmt == "text":
            text, used_fb = _decode_blob(blob)
            if text is None:
                docs.append(("", {**base_meta, "source_file": name,
                                  "drop_reason": "corrupted_encoding"}))
                continue
            decode_fallbacks += int(used_fb)
            docs.append((text, {**base_meta, "source_file": name}))
        elif fmt == "zip_text":
            # `paths` points at the archive itself (github_file); members are
            # selected by `inner_paths` (default: every .txt inside).
            inner = source.get("inner_paths", ["*.txt"])
            for zname, zblob in _extract_from_zip(blob, inner):
                text, used_fb = _decode_blob(zblob)
                if text is None:
                    decode_fallbacks += 1
                    continue
                decode_fallbacks += int(used_fb)
                if source.get("strip_gutenberg_boilerplate"):
                    text = _strip_gutenberg_boilerplate(text)
                docs.append((text, {**base_meta, "source_file": zname}))
        elif fmt == "json_array":
            docs.extend(_docs_from_json(blob, source["text_field"], base_meta))
        else:
            raise ValueError(f"source {sid}: unknown format {fmt!r}")

    if downloaded_sha:
        source["archive_sha256"] = downloaded_sha
    source["extracted_files"] = len({m.get("source_file") for _, m in docs})
    if decode_fallbacks:
        source["decoded_with_cp1252_fallback"] = decode_fallbacks
    return docs


# --------------------------------------------------------------------- #
# Main pipeline
# --------------------------------------------------------------------- #
def prepare(manifest_path: Path, out_dir: Path, raw_dir: Path,
            review_path: Path, max_docs_per_source: Optional[int]) -> Dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = manifest.get("sources", [])
    if not sources:
        raise SystemExit("manifest has no sources — nothing to prepare (Phase 3)")

    rejected: Counter = Counter()
    pii_replacements = 0
    raw_docs: List[Tuple[str, dict]] = []

    for source in sources:
        docs = collect_source_documents(source, raw_dir)
        if max_docs_per_source:
            docs = docs[:max_docs_per_source]
        for text, meta in docs:
            reason = meta.get("drop_reason")
            if reason:
                rejected[reason] += 1
                continue
            # Corrupted-record check BEFORE normalization (normalize would
            # otherwise strip the null bytes and mask the real reason).
            if "\x00" in text:
                rejected["corrupted_null_bytes"] += 1
                continue
            text = normalize_text(text)
            text, n = scrub_pii(text)
            pii_replacements += n
            reason = plausibility_reason(text)
            if reason:
                rejected[reason] += 1
                continue
            raw_docs.append((text, meta))

    kept, dup_removed = deduplicate(raw_docs)
    rejected["duplicates"] = dup_removed
    if not kept:
        raise SystemExit("no usable documents after cleaning — check sources")

    fingerprints = [doc_fingerprint(t) for t, _ in kept]
    splits = assign_splits(fingerprints)

    out_dir.mkdir(parents=True, exist_ok=True)
    split_stats: Dict[str, Any] = {}
    lang_counter: Counter = Counter()
    bn_chars = latin_chars = 0
    split_docs: Dict[str, List[Tuple[str, dict]]] = {}

    split_file = {"train": "train.txt", "validation": "val.txt", "test": "test.txt"}
    for name, indices in splits.items():
        docs_out = [kept[i] for i in indices]
        split_docs[name] = docs_out
        text_out = "\n\n".join(t for t, _ in docs_out) + "\n"
        (out_dir / split_file[name]).write_text(text_out, encoding="utf-8")
        stats = language_stats(text_out)
        bn_chars += stats["bengali_chars"]
        latin_chars += stats["latin_chars"]
        for t, _ in docs_out:
            lang_counter[classify_language(t)] += 1
        split_stats[name] = {
            "documents": len(docs_out),
            "bytes": len(text_out.encode("utf-8")),
            "bengali_chars": stats["bengali_chars"],
            "latin_chars": stats["latin_chars"],
        }

    # Leakage self-check: no fingerprint may appear in two splits.
    fp_seen: Dict[str, str] = {}
    for name, docs_out in split_docs.items():
        for t, _ in docs_out:
            fp = doc_fingerprint(t)
            if fp in fp_seen and fp_seen[fp] != name:
                raise RuntimeError(f"LEAKAGE: document in both {fp_seen[fp]} and {name}")
            fp_seen[fp] = name

    # Human-reviewable sample
    review_lines = [
        "# OQZHEVI dataset review sample",
        "",
        "Auto-generated excerpts for manual inspection. Full text is NOT committed;",
        "see datasets/manifest.json for sources and measured statistics.",
        "",
    ]
    for name in ("train", "validation", "test"):
        docs_out = split_docs[name]
        review_lines.append(f"## {name} ({len(docs_out)} documents)")
        for t, meta in docs_out[:3]:
            excerpt = " ".join(t.split())[:300]
            review_lines.append(f"- **{meta.get('source_id')}** / "
                                f"{classify_language(t)}: {excerpt} …")
        review_lines.append("")
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text("\n".join(review_lines), encoding="utf-8")

    total_docs = sum(s["documents"] for s in split_stats.values())
    statistics = {
        "documents_total": total_docs,
        "bytes_total": sum(s["bytes"] for s in split_stats.values()),
        "tokens_total": manifest.get("statistics", {}).get("tokens_total"),
        "bengali_ratio": round(bn_chars / max(1, bn_chars + latin_chars), 4),
        "english_ratio": round(latin_chars / max(1, bn_chars + latin_chars), 4),
        "language_documents": dict(lang_counter),
        "rejected": dict(rejected),
        "pii_replacements": pii_replacements,
        "measured_by": "scripts/prepare_dataset.py",
    }
    manifest["status"] = "prepared"
    manifest["last_updated"] = time.strftime("%Y-%m-%d")
    manifest["splits"] = {
        "train": "datasets/processed/train.txt",
        "validation": "datasets/processed/val.txt",
        "test": "datasets/processed/test.txt",
        "split_method": "by_document_sha1_bucket_no_leakage",
        "documents": {k: v["documents"] for k, v in split_stats.items()},
    }
    manifest["statistics"].update(statistics)
    manifest["statistics"]["per_split"] = split_stats
    manifest["preprocessing_log"].append({
        "date": time.strftime("%Y-%m-%d"),
        "steps": [
            "utf-8 decode (corrupt files dropped)",
            "NFC normalize, control-char removal, newline cleanup",
            "PII scrub (emails/URLs/phone-like digit runs -> placeholders)",
            "plausibility filter (too short/long, symbol soup, replacement chars)",
            "global sha1 dedup before splitting (leakage prevention)",
            "sha1-bucket split 90/5/5 by document",
            "Project Gutenberg boilerplate stripped when markers present",
        ],
        "rejected_counts": dict(rejected),
        "pii_replacements": pii_replacements,
    })
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Prepared {total_docs} documents "
          f"({split_stats['train']['documents']} train / "
          f"{split_stats['validation']['documents']} val / "
          f"{split_stats['test']['documents']} test)")
    print(f"Bytes: {statistics['bytes_total']:,} | "
          f"Bengali char ratio: {statistics['bengali_ratio']:.2%} | "
          f"rejected: {dict(rejected)} | PII replacements: {pii_replacements}")
    print(f"Manifest updated: {manifest_path}")
    print(f"Review sample:    {review_path}")
    return manifest


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", default="datasets/manifest.json")
    parser.add_argument("--out", default="datasets/processed")
    parser.add_argument("--raw-dir", default="datasets/raw")
    parser.add_argument("--review-sample", default="datasets/review_sample.md")
    parser.add_argument("--max-docs-per-source", type=int, default=None,
                        help="debug cap; default = all documents")
    args = parser.parse_args(argv)
    try:
        prepare(Path(args.manifest), Path(args.out), Path(args.raw_dir),
                Path(args.review_sample), args.max_docs_per_source)
    except (OSError, ValueError, RuntimeError, SystemExit) as exc:
        if isinstance(exc, SystemExit) and exc.code not in (None, 0):
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        if not isinstance(exc, SystemExit):
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
