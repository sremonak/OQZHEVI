# Artifacts & release policy

*Phase 10. What lives where, what a release contains, and why.*

## Principles

1. **Git holds source, not bulk.** Reproducible-from-code lives in
   git; regenerable or personal artifacts stay out.
2. **Every artifact keeps provenance.** Checkpoints carry
   `data_label`/`step`; logs are JSONL; reports carry `model_status`.
3. **No fabricated binaries.** Nothing is attached to a release
   unless it was actually produced by this project's own runs.

## What is IN git

| Path | Why |
|---|---|
| `oqzhevi/`, `scripts/`, `app/` | source (model, training, evaluation, inference, web app) |
| `config/*.json` | model/training/tokenizer config; `config/tokenizer.json` vocab (8192, lossless BPE) |
| `notebooks/`, `docs/` | run instructions + phase documentation (incl. Bengali guides) |
| `tests/` | the honesty + correctness suite (238 tests) |
| `datasets/processed/manifest.json` | dataset provenance (sources, sizes, splits) — **not** the raw text |

## What is NOT in git (gitignored, by design)

| Path | Where it really lives |
|---|---|
| `datasets/processed/{train,val,test,token_ids}.*` | regenerable via `scripts/prepare_dataset.py` from pinned-licensed sources |
| `artifacts/checkpoints/*` (full runs) | **owner's Google Drive**: `/content/drive/MyDrive/oqzhevi_checkpoints/` — `checkpoint_latest.pt` @5000, `checkpoint_step{4000,4500,5000}.pt`, `train_log.jsonl`, `eval_report.json` (63.8 MB each) |
| `artifacts/smoke/*`, `artifacts/eval_reports/*` | local dev proofs (20-step smoke ckpt, demo eval report) |

A fresh clone therefore honestly answers
**`MODEL NOT TRAINED YET`** at every entry point until a checkpoint is
supplied — never a silent fallback, never a third-party model.

## Release policy (GitHub Releases)

- **Tag:** `v1.0.0` on `main` after Phase 10 merges — marks completion
  of the 10-phase roadmap (code + docs + tests), **not** model quality.
- **Release notes contain:** phase summary, honest limitations pointer
  (`docs/LIMITATIONS.md`), measured numbers *with* `model_status` and
  the "not a benchmark" label, and this policy.
- **Release assets:** source archive only (GitHub-generated
  `.zip/.tar.gz`). **No weight binaries are attached by default** —
  weights are personal-run artifacts on the owner's Drive; attaching
  them later (e.g. to a free Hugging Face Space) is an explicit owner
  decision, recorded in the release notes if it happens.
- **Never in a release:** datasets from third parties beyond their
  license terms, secrets, paid-resource exports, or numbers that were
  not computed by the runs cited above.

## How to verify any claim yourself

```bash
python scripts/train.py --check-config          # config self-check
python scripts/generate.py --status             # checkpoint honesty probe
pytest -q                                       # full suite
python scripts/evaluate.py --checkpoint <ckpt>  # recompute held-out metrics
```

If a document states a number, one of these commands (or a file listed
above) is its source — if you cannot find the source, treat the number
as unverified and tell us.
