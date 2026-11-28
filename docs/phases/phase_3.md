# Phase 3 Report — Tokenizer & dataset pipeline

**Date:** 2026-11-28
**Branch:** `arena/5c2691a3-oqzhevi` → PR to `main` (Phases 1–2 merged)
**Model trained?** ❌ **NO — a tokenizer and dataset now exist; the model itself is still randomly initialized and untrained.**

## What was completed

1. **Dataset sources (4), all reachable via allowed hosts only, with pinned commit SHAs and licenses:**

   | Source | Content | License | Files |
   |---|---|---|---|
   | `nltk/nltk_data` @ `550b662` | 18 classic English books (Gutenberg) | Public domain (USA) + PG terms | 18 |
   | `cltk/bengali_text_wikisource` @ `634f617` | গীতাঞ্জলি, শকুন্তলা, পাণ্ডব গীতা | CC-BY-SA-3.0 (declared in repo) | 28 |
   | `Rifat770-coder/BoiRAG` @ `3b8e97b` | কপালকুণ্ডলা (1870 novel), 32 chapters | Public Domain (author d. 1894) | 32 (1 JSON) |
   | `jgm/doclayout` @ `6349330` | UDHR in Bengali | Public Domain (UN) | 1 |

   Rejected candidates are recorded honestly in `manifest.json → considered_and_rejected` (NC-licensed, no-license, word-list, and sensitive-content datasets).

2. **`oqzhevi/data/pipeline.py`** — stdlib-only cleaning: NFC normalization, control-char removal, PII scrubbing (emails/URLs/phone-like numbers → placeholders), plausibility filter, **global sha1 dedup before splitting** (leak prevention), script-based language stats, deterministic 90/5/5 sha1-bucket split with non-empty-split guarantee.
3. **`scripts/prepare_dataset.py`** — full downloader (codeload tarballs + GitHub contents API only), text/zip/json-array extractors, Gutenberg boilerplate stripping, leakage self-check at runtime, real-statistics manifest update, review-sample generation.
4. **`scripts/train_tokenizer.py` + `oqzhevi/tokenizer.OqzheviTokenizer`** — byte-level BPE (HF `tokenizers`), `initial_alphabet` = full 256-byte set, `<eos>` special token, **lossless round-trip enforced on train/val/test before saving**, real corpus statistics written to `config/tokenizer_report.json` and the manifest.
5. **`config/tokenizer.json`** — trained tokenizer, vocab **8192** (matches `model_config.json`; cross-checked), committed so Colab runs never need to retrain it.

## Measured results (real runs, not estimates)

```
Documents          : 79  (train 70 / validation 4 / test 5)   rejected: 0
Prepared bytes     : 12,214,301
Language documents : 61 Bengali, 18 English
Char ratio         : 1.61% Bengali script / 98.39% Latin
PII replacements   : 21   (cp1252-decoded files: 2, recorded)
Tokenizer          : byte-level BPE, vocab 8192 (requested 8192)
Train corpus       : 10,833,431 bytes -> 3,047,957 tokens
Total tokens       : 3,433,588 (train+val+test, measured by encoding)
Round-trip         : lossless = True on ALL THREE splits
```

## Files created or changed

```
NEW  oqzhevi/data/pipeline.py        (cleaning/dedup/split core)
NEW  tests/test_data_pipeline.py     (13 tests incl. offline end-to-end)
NEW  tests/test_tokenizer.py         (fixture-trained BPE + real-artifact tests)
EDIT oqzhevi/data/__init__.py        (exports)
EDIT oqzhevi/tokenizer/__init__.py   (OqzheviTokenizer wrapper)
EDIT scripts/prepare_dataset.py      (stub -> full implementation)
EDIT scripts/train_tokenizer.py      (stub -> full implementation)
EDIT datasets/manifest.json          (4 sources + measured statistics)
EDIT datasets/README.md              (status with real numbers)
EDIT datasets/review_sample.md       (auto-generated, committed)
NEW  config/tokenizer.json           (trained artifact, 546 KB)
NEW  config/tokenizer_report.json    (measured stats)
EDIT config/training_config.json     (tokenizer path -> config/tokenizer.json)
EDIT tests/test_honest_status.py     (stubs -> --help + honesty checks)
EDIT tests/test_repo_structure.py    (Phase-3 files required)
EDIT .github/workflows/ci.yml        (+ pip install tokenizers)
EDIT README.md, docs/roadmap.md      (Phase 3 status)
NEW  docs/phases/phase_3.md          (this file)
```

## Tests executed (real output)

```
$ python3 -m pytest tests/ -q
106 passed in 4.48s
```

(Previously-skipped real-tokenizer tests now execute: real round-trip + report honesty verified.)

## Errors found and fixed (all by tests/real runs, honest list)

1. **Tarball path matching**: members are prefixed `repo-sha/…` → `data/chapters.json` matched nothing (0 Bengali novel docs). Fixed with repo-relative matching.
2. **Zip inner paths**: the Gutenberg zip's own path was reused as its member pattern → 0 English books. Added `inner_paths`.
3. **Split filename**: wrote `validation.txt` but everything expects `val.txt`.
4. **Two PG books are cp1252, not UTF-8** (chesterton-ball, shakespeare-caesar) → silently skipped. Added UTF-8→cp1252 fallback, counted in manifest.
5. **`MAX_DOC_CHARS=2 MB` dropped the KJV Bible (4.3 MB)** → raised to 5 MB, re-measured.
6. **Tokenizer not lossless**: newline byte missing from vocab during line-based training; then **`add_tokens` for missing bytes corrupted non-ASCII output** (AddedTokens are matched against raw text before byte-transformation — 'æ' in "Cæsar" was intercepted). Final fix: `initial_alphabet=ByteLevel.alphabet()` (model-vocab byte tokens inside the 8192 budget) → lossless on all splits.
7. **Null-byte check was dead code** (normalization stripped nulls first) → check moved before normalize so `corrupted_null_bytes` is a real, counted reason.
8. **`tokens_total` summed a float key** (`tokens_per_char…`) → now sums only the three integer split counters (3,433,588 int).
9. Test bugs fixed along the way: plausibility fixture, vocab-cap bound (8192 exact now), manifest SHA for doclayout.

## Known limitations (honest)

- **Bengali bytes are only 1.61% of the corpus** — English books dominate volume. Bengali-heavy data addition is a Phase-6 improvement; all numbers will be re-measured, never assumed.
- Corpus is small (~12 MB) — appropriate for a tiny prototype, not a serious LM.
- Split sizes are small (4 val / 5 test docs) because documents are whole books/chapters.
- No model training has occurred. Tokenizer + data existing ≠ model trained.

## Next action for the owner

Merge the Phase 3 pull request ("Merge pull request" → "Confirm merge"). Phase 4 (Colab/Kaggle notebooks) follows — still no cloud login needed from the owner until the notebooks are ready to run.
