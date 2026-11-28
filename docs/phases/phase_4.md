# Phase 4 Report — Colab & Kaggle notebooks

**Date:** 2026-11-28
**Branch:** `arena/5c2691a3-oqzhevi` → PR to `main` (Phases 1–3 merged)
**Model trained?** ❌ **NO — notebooks exist; no cloud training has been run or claimed.**

## What was completed

1. **Five platform-adaptive notebooks** (detect Colab / Kaggle / local at runtime), all runnable from an Android phone browser:
   - **01_environment_check** — CPU cores, RAM (`/proc/meminfo`), GPU/VRAM (`torch.cuda`), disk; installs free deps; clones the repo; **honest hardware verdict** against `training_config.json` requirements; explicitly never starts a paid runtime or a GPU-wait loop.
   - **02_dataset_preparation** — runs the real `scripts/prepare_dataset.py`, then prints **only measured manifest statistics** (documents, bytes, token counts, licenses per source) and the review sample.
   - **03_tokenizer_training** — verifies the committed BPE (vocab 8192, lossless per split, real round-trips on Bengali + English strings), optional retrain (~15 s) with the real report.
   - **04_train_oqzhevi** — hardware recap, `train.py --check-config`, builds the model **from random weights**, asserts fresh-init loss near ln(8192) ≈ 9.01, then an **honest STOP cell**: scans `oqzhevi/training/` and prints "TRAINING LOOP NOT IMPLEMENTED YET (Phases 5-6) — no model has been trained". Documents Phase-6 checkpoint storage plans (Colab→Drive, Kaggle→`/kaggle/working`).
   - **05_model_evaluation** — scans for real checkpoint/log files; with none present prints **"MODEL NOT TRAINED YET"** and runs `generate.py` to demonstrate the CLI's refusal (exit 1).
2. **`notebooks/README.md`** — run instructions for both platforms with **Bengali instructions** for the owner (Colab link pattern, Run-all, Kaggle import + the **Internet toggle** requirement), free-tier limits stated honestly.
3. **Failure UX:** clone cells catch network failures and print Bengali guidance (Kaggle: Settings → Internet → ON) instead of opaque stack traces.

## Files created or changed

```
NEW  notebooks/01_environment_check.ipynb   (7 cells, real probes)
NEW  notebooks/02_dataset_preparation.ipynb (6 cells)
NEW  notebooks/03_tokenizer_training.ipynb  (5 cells)
NEW  notebooks/04_train_oqzhevi.ipynb       (8 cells, honest stop)
NEW  notebooks/05_model_evaluation.ipynb    (5 cells, honest status)
NEW  notebooks/README.md                    (EN + বাংলা instructions)
NEW  tests/test_notebooks.py                (32 checks)
EDIT tests/test_repo_structure.py           (notebook files required)
NEW  docs/phases/phase_4.md                 (this file)
EDIT docs/roadmap.md, README.md             (Phase 4 status)
```

## Tests executed (real output)

```
$ python3 -m pytest tests/ -q
147 passed in 6.63s
```

Notebook test coverage (32): nbformat validity + cell ids, **clean commit (no outputs/execution counts)**, no secret patterns, Colab+Kaggle detection present, platform README checks, honesty markers in 04/05, and **static compilation of every code cell** (IPython `!`/`%` magics masked → `ast.parse`).

## Errors and fixes

- No runtime errors: notebooks are intentionally **not executed in CI** (they need a notebook runtime/network); instead every cell is statically compiled and structurally validated — a syntax error in any cell fails the suite.
- Patched during authoring: clone cells initially raised raw `FileNotFoundError` when Kaggle had internet off → replaced with guarded `os.system` + Bengali instruction (5 cells patched).

## What remains incomplete

- Notebook 04's **training cells** — deliberately absent until Phase 5 (CPU smoke loop) and Phase 6 (GPU loop + Drive/Kaggle checkpointing + resume) exist. The notebook says so honestly.
- Notebook 05's **metric cells** — Phase 7.
- **No Colab/Kaggle session has been run by me** — I cannot log into the owner's accounts. When training time comes (Phase 6), the owner will get step-by-step Bengali instructions.

## Next action for the owner

Merge the Phase 4 pull request. **After merging, an optional but useful step:** try running notebook 01 on Colab from your phone and tell me whether it printed "CPU smoke test: OK" — this verifies your Colab works. (Bengali steps are in `notebooks/README.md`.) Phase 5 (CPU smoke training tests) continues regardless.
