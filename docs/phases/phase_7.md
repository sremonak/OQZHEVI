# Phase 7 — Checkpoint validation & evaluation

**Status: ✅ delivered (suite + tests + local end-to-end run); the trained
5000-step checkpoint's report is produced by the owner's Colab run of
notebook 05 (no evaluation numbers are invented before that).**

## Goal

Measure a checkpoint honestly: held-out loss/perplexity (overall and
per-language Bengali/English), generation samples with repetition
checks, learning curves, reproducibility — and never conflate a random,
partial, or completed run, nor dress any of it up as a benchmark.

## What was built

### `oqzhevi/evaluation/metrics.py`
- `compute_loss` — deterministic mean NLL over **contiguous,
  non-overlapping blocks** (every token scored once, correct
  position-weighting); `perplexity` with an overflow guard (returns
  `None` instead of `inf`, which would corrupt JSON).
- `evaluate_split` — overall loss on a split file **plus per-language
  loss**: blank-line segments are re-classified with the pipeline's own
  `classify_language` rule, concatenated into one stream per language
  (bn/en/mixed/other), and scored — so no tokens are dropped for
  being in short segments. True document counts come from the dataset
  manifest (`documents_in_manifest`), never from segment parsing (a
  document may contain internal blank lines — found and fixed during
  development). The note records that the test split holds few
  documents, so per-language values are **indicative, not precise**.
- `repetition_stats` — distinct-1/distinct-2, repeated-trigram
  fraction, `possible_collapse` (heuristic flag, explicitly not a
  benchmark).
- `generate_samples` — seeded (`torch.manual_seed(seed+i)`) bilingual
  prompts → identical text on re-run; repetition stats per sample.
- `extract_curves` — train/eval loss series from the Phase-5/6 JSONL
  log (a step record may carry both losses — handled).
- `model_status` — `not_a_trained_model` (non-REAL_CORPUS) /
  `partially_trained` (< schedule) / `trained_to_schedule_completion`
  (≥ config `max_steps`). Every report and print carries it.

### `scripts/evaluate.py`
Flow: checkpoint exists? → configs/corpus/tokenizer exist? → device →
load **project-only** checkpoint → metrics → seeded generation →
curves → `eval_report.json` → summary. Refusals are honest and typed:
- exit 1 `CHECKPOINT NOT FOUND … no evaluation numbers have been produced`
- exit 2 `CORPUS NOT FOUND … no evaluation numbers have been produced`

Report schema `oqzhevi_eval_report/v1` includes checkpoint provenance
(step, data_label, train_loss_at_save), `model_status`, overall +
by-language metrics, generation samples with repetition stats, curves,
environment, and an explicit `honesty` field ("Not a benchmark: no
external model or leaderboard is involved…").

`--data-dir` / `--checkpoint` / `--report` / `--log` / `--device` /
`--seed` flags make it testable and Colab-friendly (point at the Drive
checkpoint).

### Notebook 05 + docs
- Phase-7 cells: Drive mount → locate `checkpoint_latest.pt` → run
  `evaluate.py` → print the summary (loss, bn/en, curves, report path),
  with a Bengali "how to read the results" table and the honest
  no-checkpoint fallback (`MODEL NOT TRAINED YET`) preserved.
- README/roadmap/notebooks README updated.

## Local end-to-end run (measured, this machine)

A real 20-step smoke checkpoint (`REAL_CORPUS`, `partially_trained`)
was evaluated on the held-out **test** split (246,784 tokens, 964
blocks, deterministic):

```
model_status: partially_trained   (a 20-step model — NOT the trained one)
test loss  : 7.09766 | perplexity : 1209.13
[bn] loss 9.303046 | ppl 10971.39 | 26 segments, 4096 tokens  (indicative)
[en] loss 7.148742 | ppl 1272.50  | 2376 segments, 237824 tokens (indicative)
curves     : 20 train points, 1 eval point (from the smoke log)
```

This proves the pipeline end-to-end on real data. It is **not** the
evaluation of the trained model: the 5000-step T4 checkpoint lives on
the owner's Drive, and its numbers come only from notebook 05's
Phase-7 cells (the same script, `--checkpoint` pointed at Drive).

## Tests (`tests/test_evaluation.py`, 15 tests + CLI refusal updates)

Determinism (identical loss across runs), metric sanity (overfitting a
fixture lowers measured loss; `perplexity = exp(loss)`; overflow →
None), status labelling (all three labels), collapse vs varied text,
seed-identical generation, curve extraction (both loss fields, missing
file honesty), per-language grouping on a tmp split with the real
tokenizer, CLI: refusal without checkpoint (exit 1) / without corpus
(exit 2), full report + **cross-run reproducibility** (identical loss
and identical sample text), partial-checkpoint labelling.

**Suite: 207 passed** (after this phase; CI re-verifies).

## Errors found & fixed during Phase 7
1. `train.py --smoke` without `--log` crashed (`Path(None)`) — tests
   had always passed explicit paths; default restored for smoke mode.
2. Segment over-fragmentation inflated per-language "document" counts
   (168 "docs" in a 5-document test split) → segment-based streams +
   manifest doc counts + honest naming.
3. Curve extraction dropped eval losses that shared a record with
   train losses (elif → independent ifs).

## Real-checkpoint evaluation — owner's Colab (2026-11-28) ✅

The owner ran notebook 05's Phase-7 cells against the Drive checkpoint
(5000/5000 steps). Verbatim summary from `eval_report.json`:

```
model_status : trained_to_schedule_completion
test loss    : 4.182908 | perplexity: 65.55624345518697
  bn: loss 2.494228 | ppl 12.11237777317409 (4096 tokens)
  en: loss 4.530704 | ppl 92.82385726616971 (237824 tokens)
full report  : /content/drive/MyDrive/oqzhevi_checkpoints/eval_report.json
```

Reading (honestly):
- held-out test loss **4.18** vs random-start ≈ ln(8192) ≈ 9.01 — the
  model learned real structure on this corpus; it is consistent with
  the training log's eval@5000 = 4.2269 (different split, same scale).
- **bn 2.49 on only 4,096 tokens is indicative** (very few Bengali
  test segments; corpus is 1.61% Bengali by chars) — quoted only with
  its sample size, never as "the Bengali score".
- en 4.53 on 237,824 tokens is the reliable headline number.
- NOT a benchmark: no external system was evaluated or compared.

## What remains
1. **Owner action:** run notebook 05 Phase-7 cells in Colab →
   `eval_report.json` for the 5000-step model (loss, bn/en, samples,
   curves) → paste the summary back; the numbers get recorded in the
   README with `model_status=trained_to_schedule_completion`.
2. Phase 8 inference → Phase 9 web app → Phase 10 release.
