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

## Status

| Item | Status |
|---|---|
| Manifest schema | ✅ Phase 1 |
| Actual sources registered | ⏳ Phase 3 — currently **none** |
| Prepared train/val/test files | ⏳ Phase 3 — currently **none** |
| Token counts | ⏳ Phase 3 — currently **none** |
