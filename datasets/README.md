# Datasets — OQZHEVI AI

This directory holds **manifests and documentation only**. Raw text data is never committed to Git (see `.gitignore`); it is downloaded/prepared at runtime by `scripts/prepare_dataset.py` (Phase 3).

## Policy

1. **Languages:** Bengali and English (mixed corpus).
2. **Licensing:** public-domain or clearly permissive licenses only (e.g. CC0, CC-BY, MIT, Apache-2.0). The license, source URL, version, and retrieval date of **every** source must be recorded in [`manifest.json`](manifest.json) *before* the data is used.
3. **No scraping against site terms.** No private, sensitive, or personal data (PII). No data whose license forbids the intended use.
4. **Quality:** duplicates removed, corrupted/malformed records dropped, encoding fixed (UTF-8).
5. **Splits:** train/validation/test split **by document** (not by line) to prevent leakage. Exact split sizes are recorded after real preparation — never guessed.
6. **Reviewable sample:** a small human-readable sample (~50 documents) is exported for manual inspection.
7. **Honesty:** dataset size and token counts are reported only from actual prepared files (file sizes, line counts, tokenizer output). Fabricated numbers are prohibited.

## Status (real measured numbers, 2026-11-28)

| Item | Status |
|---|---|
| Manifest schema | ✅ Phase 1 |
| Sources registered (pinned SHAs + licenses) | ✅ Phase 3 — 4 sources: NLTK/Gutenberg (PD, 18 English books), CLTK Bengali Wikisource (CC-BY-SA-3.0), কপালকুণ্ডলা (PD 1870), UDHR Bengali (PD) |
| Prepared train/val/test files | ✅ Phase 3 — **79 documents** (70/4/5), **12,214,301 bytes**; rejected 0; PII replacements 21 |
| Token counts | ✅ Phase 3 — **3,433,588 tokens** total (train 3,047,957 / val / test), measured by `scripts/train_tokenizer.py` |
| Language mix | 61 Bengali docs + 18 English docs; char ratio **1.61% Bengali / 98.39% Latin** (honest: English books dominate bytes) |
| Tokenizer | ✅ `config/tokenizer.json` — byte-level BPE, vocab **8192**, lossless round-trip on all splits |
| Review sample | ✅ `datasets/review_sample.md` (3 excerpts per split) |

Known limitation: Bengali share of bytes is small (~1.6%). Scaling Bengali data (more PD books) is a documented Phase-6 improvement — numbers here will be re-measured if sources change, never guessed.
