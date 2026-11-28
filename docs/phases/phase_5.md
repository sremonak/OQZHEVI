# Phase 5 Report — CPU smoke tests

**Date:** 2026-11-28
**Branch:** `arena/5c2691a3-oqzhevi` → PR to `main` (Phases 1–4 merged)
**Model trained?** ❌ **NO — a 20-step CPU smoke test ran (pipeline proof only). Real training (Phase 6) has not started; no full-training checkpoint or log exists.**

## What was completed

1. **`oqzhevi/training/loop.py`** — the shared training core (Phase 6 will build the full run on it):
   - `train_loop()`: AdamW (config betas/decay), **linear warmup + cosine decay** (`lr_at`), gradient accumulation, per-step JSONL logging (`run_start` / step records / `run_end`), periodic checkpointing with **optimizer state + step + data_label**, `resume_from` support, non-finite-loss hard stop, optional measured eval loss.
   - `load_token_ids()` (real corpus via project tokenizer) and `synthetic_token_ids()` (**clearly labeled fixture** — learnable motif pattern for CI; never claimed as data).
   - Returns only measured fields (`first_loss`, `final_loss`, `decreased`, `all_finite`, …) plus the trained model reference (documented resume semantics).
2. **`scripts/train.py`** — new `--smoke` mode (CPU forced, step budget from `hardware.cpu_smoke_test_steps`, small micro-batch, short warmup so movement is visible), `--fixture` for CI, `--resume`, honest banner ("pipeline proof — NOT a real training run"), post-run **checkpoint reload verification**, exit code 0 only if finite ∧ decreased ∧ reload verified. Default invocation still refuses with "full training is not implemented yet (Phase 6)".
3. **Notebook 04** gained a smoke cell (skips honestly if the dataset isn't prepared).
4. **Honesty test refined**: full-training artifacts (`artifacts/checkpoints/`, `artifacts/logs/train_log.jsonl`) must not exist; any `.pt` on disk must live under `artifacts/smoke/` and declare `REAL_CORPUS`/`SYNTHETIC_FIXTURE` provenance with ≤ 100 steps.

## Real smoke test executed here (actual output)

```
$ python3 scripts/train.py --smoke
OQZHEVI CPU SMOKE TEST (Phase 5)
 data          : REAL_CORPUS datasets/processed/train.txt
 steps         : 20  (micro_batch=4 x grad_accum=1)
 model         : 5,310,720 parameters (random init)
step 20: loss 6.6850 eval 7.0024 -> checkpoint saved
checkpoint reload verified: True (step 20, data_label 'REAL_CORPUS …')
first loss    : 9.0584        <- matches ln(8192) ≈ 9.01 as theory predicts
final loss    : 6.6850
eval loss     : 7.0024
all finite    : True | decreased: True | elapsed: 10.375s
SMOKE TEST PASSED: the training pipeline works on CPU.
Status remains: model NOT trained (a few smoke steps are not training).   [exit 0]
```

Log: `artifacts/smoke/train_log.jsonl` · Checkpoint: `artifacts/smoke/smoke_checkpoint.pt` — **both gitignored** (never committed).

CI also runs `--smoke --fixture` (synthetic tokens) plus resume/reproducibility tests.

## Files created or changed

```
NEW  oqzhevi/training/loop.py         (train_loop, schedule, batching, resume)
NEW  tests/test_training_smoke.py     (16 tests)
EDIT oqzhevi/training/__init__.py     (exports)
EDIT scripts/train.py                 (--smoke/--fixture/--resume; honest refusal kept)
EDIT notebooks/04_train_oqzhevi.ipynb (+ smoke cell)
EDIT tests/test_honest_status.py      (smoke-aware artifact rules)
EDIT tests/test_repo_structure.py
NEW  docs/phases/phase_5.md           (this file)
EDIT docs/roadmap.md, README.md, notebooks/README.md (Phase 5 status)
```

## Tests executed (real output)

```
$ python3 -m pytest tests/ -q
170 passed in 28.35s
```

Highlights: fixture loss 40-step drop to <70% of first loss; JSONL logs verified monotonic + finite; checkpoint→resume continues; same seed ⇒ bit-identical losses; CLI fixture smoke passes; CLI resume passes; real-corpus-missing exits 2 with guidance; default refusal intact.

## Errors and fixes (this phase)

1. Bogus assertion written in `test_loop_loss_decreases_on_fixture` (`first_loss == isfinite(...)`) → corrected to real finiteness + threshold checks.
2. `torch.is_grad_enabled()` misused as a context manager → removed.
3. **Real bug:** after `--resume`, `train_loop` rebinds its model from the checkpoint while the CLI compared the stale caller-side object → "reload verified: False". Fixed by returning the trained model in the result (`result["model"]`) and comparing that; resume CLI test now passes.
4. New smoke `.pt` on disk tripped the Phase-2 honesty test → test made precise (full-training artifacts forbidden; smoke area allowed with provenance + ≤100 steps).

## What remains incomplete

- **Phase 6:** full-size training run — GPU/VRAM detection, memory estimation, mixed precision when compatible, frequent checkpoints to Google Drive (Colab) / `/kaggle/working` (Kaggle), resume after session loss, real JSONL training logs at full step counts. This requires the owner's free Colab/Kaggle sessions (manual Bengali instructions will be provided).
- Evaluation (7), inference (8), web app (9), release (10).
- **The model is NOT trained**: 20 smoke steps on CPU are not training; README status and every script say so.

## Next action for the owner

Merge the Phase 5 pull request ("Merge pull request" → "Confirm merge"). Phase 6 needs your free cloud account, so after merging, wait for my Bengali step-by-step Colab instructions — do not start any paid runtime.
