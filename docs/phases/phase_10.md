# Phase 10 — Documentation & release (final phase)

**Status: ✅ delivered (final docs + limitations report + artifacts
policy); the `v1.0.0` tag + GitHub Release are created on `main` right
after this PR merges.**

## Goal (roadmap row 10)

"Final docs, honest limitations report, tagged release with artifacts
policy" — close the 10-phase roadmap without inflating anything.

## What was delivered

### `docs/LIMITATIONS.md` — the honest limitations report
- One-line project definition + a **measured-facts table** (params,
  corpus, training, held-out metrics — every row sourced, every metric
  labelled *not a benchmark*, bn sample size 4096 tokens called out as
  indicative).
- **12 explicit limitations**: tiny corpus, 1.61 % Bengali share,
  5.3 M params / incoherent output, 256-token windowing, no instruction
  tuning or safety filter, no benchmarks by design, tiny bn eval
  sample, free-tier limits, Android = Colab cells only, demo-grade web
  app, weights-not-in-git refusal, local reproducibility only.
- **Future work clearly marked as NOT done** (more data, bigger model,
  instruction tuning, external benchmarks — the last deliberately out
  of scope).

### `docs/ARTIFACTS_POLICY.md` — where everything lives
- In git: source, configs, tokenizer vocab, docs, tests, manifest.
- Out of git (by design): corpora, checkpoints, logs, reports — with
  the exact Drive path for the full-run artifacts.
- **Release policy:** `v1.0.0` = roadmap completion (not model
  quality); release notes carry limitations + sourced numbers;
  **source archive only — no weight binaries by default**; never any
  third-party data/secret/paid exports.
- "How to verify any claim yourself" commands.

### README final pass
- Fixed the stale **Benchmark row** (it still said "nothing has been
  measured — Phase 7 will evaluate" although the evaluation row above
  carries the real numbers): now states benchmarks are **None and
  deliberately never run**; our metrics are held-out loss on our own
  corpus, not a benchmark.
- Added the Phase-10 status row + links to `LIMITATIONS.md` /
  `ARTIFACTS_POLICY.md`.

### Release (post-merge step)
```bash
git tag -a v1.0.0 -m "OQZHEVI v1.0.0 — 10/10 roadmap phases complete"
git push origin v1.0.0
gh release create v1.0.0 --title "..." --notes-file release_notes.md
```
Notes = phase summary + honest limitations + sourced numbers with
`model_status` + artifacts policy. (Executed immediately after this
PR merges; recorded in the PR report.)

## Tests

Docs-only phase — structure tests extended with the three new paths.
**Suite: 241 passed** (CI re-verifies).

## What remains after this phase

Nothing from the roadmap — **10/10 phases complete**. Optional future
work lives in `docs/LIMITATIONS.md` (explicitly not started): more
data, larger/longer training, instruction tuning, a permanent free HF
Space. The project ends where honesty requires it: a fully tested,
free-only, end-to-end pipeline with a small experimental model and no
benchmark claims, ever.
