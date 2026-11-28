#!/usr/bin/env python3
"""Train the OQZHEVI tokenizer on the project's own corpus (Phase 3).

Trains a byte-level BPE tokenizer (Hugging Face `tokenizers`) on the
prepared train split, verifies lossless round-trips, writes real corpus
statistics, and updates datasets/manifest.json with the measured token
count (never a guess).

Usage:
    python scripts/train_tokenizer.py
    python scripts/train_tokenizer.py --corpus datasets/processed/train.txt \
        --vocab-size 8192 --out config/tokenizer.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402

SPECIAL_TOKENS = ["<eos>"]


def build_tokenizer(vocab_size: int, min_frequency: int = 2):
    """Create a byte-level BPE tokenizer + its trainer (not yet trained).

    `initial_alphabet=ByteLevel.alphabet()` puts all 256 byte tokens into the
    MODEL vocabulary (counted inside vocab_size) so encoding can never lose a
    byte. Crucially these are plain model tokens, NOT `add_tokens` AddedTokens
    — AddedTokens are matched against raw text before byte-transformation and
    corrupt non-ASCII output (bug found by the round-trip test: 'æ' in
    'Cæsar' was intercepted as a literal AddedToken).
    """
    from tokenizers.pre_tokenizers import ByteLevel

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
        initial_alphabet=ByteLevel.alphabet(),
    )
    return tok, trainer


def train(corpus_path: Path, vocab_size: int, out_path: Path,
          report_path: Path, manifest_path: Optional[Path],
          min_frequency: int) -> dict:
    if not corpus_path.is_file():
        raise SystemExit(
            f"corpus not found: {corpus_path} — run scripts/prepare_dataset.py first"
        )
    corpus_text = corpus_path.read_text(encoding="utf-8")
    if not corpus_text.strip():
        raise SystemExit(f"corpus is empty: {corpus_path}")

    started = time.time()
    tok, trainer = build_tokenizer(vocab_size, min_frequency)

    def _line_iterator():
        # Include the trailing newline so the 'Ċ' (LF) byte is observed and
        # learned — otherwise it would be missing from the vocabulary and
        # silently dropped at encode time (found by the round-trip test).
        for line in corpus_text.split("\n"):
            if line.strip():
                yield line + "\n"

    tok.train_from_iterator(_line_iterator(), trainer=trainer)
    train_seconds = round(time.time() - started, 2)

    # ---- real measurements -------------------------------------------
    from tokenizers.pre_tokenizers import ByteLevel

    enc = tok.encode(corpus_text, add_special_tokens=False)
    tokens_train = len(enc.ids)
    roundtrip_ok = enc.ids and tok.decode(enc.ids) == corpus_text

    # val/test must encode losslessly too (initial_alphabet guarantees it);
    # refuse to ship a tokenizer that silently drops characters anywhere.
    split_roundtrips = {"train": bool(roundtrip_ok)}
    for name in ("val", "test"):
        p = corpus_path.parent / f"{name}.txt"
        if p.is_file():
            t = p.read_text(encoding="utf-8")
            split_roundtrips[name] = tok.decode(tok.encode(t, add_special_tokens=False).ids) == t
    all_lossless = all(split_roundtrips.values())

    stats = {
        "algorithm": "bpe_bytelevel",
        "special_tokens": SPECIAL_TOKENS,
        "vocab_size_requested": vocab_size,
        "vocab_size_actual": tok.get_vocab_size(),
        "min_frequency": min_frequency,
        "corpus_path": str(corpus_path),
        "corpus_bytes": len(corpus_text.encode("utf-8")),
        "corpus_chars": len(corpus_text),
        "tokens_train_split": tokens_train,
        "tokens_per_char_train_split": round(tokens_train / max(1, len(corpus_text)), 4),
        "roundtrip_lossless": bool(all_lossless),
        "roundtrip_per_split": split_roundtrips,
        "initial_alphabet_bytes": len(ByteLevel.alphabet()),
        "train_seconds": train_seconds,
        "trained_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    # token counts for other splits (honest, measured)
    processed_dir = corpus_path.parent
    for name in ("val", "test"):
        p = processed_dir / f"{name}.txt"
        if p.is_file():
            text = p.read_text(encoding="utf-8")
            stats[f"tokens_{name}_split"] = len(tok.encode(text, add_special_tokens=False).ids)

    if not all_lossless:
        raise SystemExit(
            f"FATAL: tokenizer round-trip is not lossless on {split_roundtrips} "
            "— refusing to save"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    stats["tokenizer_path"] = str(out_path)
    stats["tokenizer_sha256"] = __import__("hashlib").sha256(
        out_path.read_bytes()
    ).hexdigest()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    total_tokens = sum(
        int(stats[k]) for k in ("tokens_train_split", "tokens_val_split", "tokens_test_split")
        if k in stats
    )
    if manifest_path and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.setdefault("statistics", {})["tokens_total"] = total_tokens
        manifest["tokenizer"] = {
            "path": str(out_path),
            "vocab_size": stats["vocab_size_actual"],
            "algorithm": stats["algorithm"],
            "trained_utc": stats["trained_utc"],
            "corpus_tokens": total_tokens,
            "lossless_roundtrip": stats["roundtrip_lossless"],
        }
        manifest["last_updated"] = time.strftime("%Y-%m-%d")
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    print(f"Tokenizer trained: vocab {stats['vocab_size_actual']} "
          f"(requested {vocab_size}) in {train_seconds}s")
    print(f"Corpus: {stats['corpus_bytes']:,} bytes / {stats['corpus_chars']:,} chars -> "
          f"{stats['tokens_train_split']:,} tokens (train split), "
          f"lossless round-trip: {stats['roundtrip_lossless']}")
    print(f"Saved: {out_path}")
    print(f"Report: {report_path}")
    return stats


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default="datasets/processed/train.txt")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--out", default="config/tokenizer.json")
    parser.add_argument("--report", default="config/tokenizer_report.json")
    parser.add_argument("--manifest", default="datasets/manifest.json")
    parser.add_argument("--no-update-manifest", action="store_true")
    args = parser.parse_args(argv)
    train(Path(args.corpus), args.vocab_size, Path(args.out), Path(args.report),
          None if args.no_update_manifest else Path(args.manifest),
          args.min_frequency)
    return 0


if __name__ == "__main__":
    sys.exit(main())
