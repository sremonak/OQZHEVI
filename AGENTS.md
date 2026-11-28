# AGENTS.md — Rules for AI agents working on OQZHEVI AI

This file defines how any AI agent (Arena, Codex, Copilot, Claude Code, …) must work in this repository.

## Project identity

- **Name:** OQZHEVI AI — *Intelligence Beyond Limits*
- **Goal:** a small experimental decoder-only Transformer language model, trained **from random initialization** with its own tokenizer, config, pipeline, and evaluation — using **only free resources**.
- **Owner constraints:** Android phone only, no PC, no budget, cannot write/debug code manually. When human action is required, **STOP** and give simple **Bengali** instructions.

## Absolute rules

1. **Never fabricate.** No invented benchmarks, dataset sizes, training curves, or "training completed" claims. Only real logs/checkpoints/test output count as evidence.
2. **Never claim training ran** unless you actually executed it and saw the logs.
3. **Never commit secrets** (keys, tokens, passwords, `.env`) or private/personal data.
4. **Never require paid services.** Free tier only: GitHub, Colab Free, Kaggle Free. Respect free-tier limits honestly (quotas, session timeouts, no guaranteed GPU).
5. **Never use a pretrained model** as OQZHEVI's weights or as a hidden inference fallback.
6. **Never start expensive/unbounded jobs** (no infinite GPU-wait loops; stop safely on OOM).
7. **Preserve working code.** Inspect before editing; don't overwrite tests that pass.

## Phase workflow (see docs/roadmap.md)

For every phase: (1) inspect existing files → (2) plan → (3) implement → (4) run tests → (5) fix errors → (6) document limitations → (7) commit on the working branch → (8) open/update a PR.

Work in small, verifiable increments. Do not skip ahead to training before Phases 2–5 pass.

## Definition of done for any phase

- [ ] Code/docs for the phase exist and match the repo structure (or deviations are documented).
- [ ] `pytest tests/ -v` passes locally (and in GitHub Actions CI).
- [ ] Phase report updated in `docs/phases/phase_N.md` with **real** test output.
- [ ] Honest Bengali status report given to the owner, ending with the exact next action.
- [ ] Changes committed and pushed to the session's working branch; PR opened/updated.

## Model-state vocabulary (use precisely)

| Term | Meaning |
|---|---|
| Randomly initialized | Weights exist, never trained — outputs are noise. |
| Partially trained | Some real training steps completed, logs exist. |
| Successfully trained | Full training run completed with logs + checkpoints. |
| Instruction-tuned | Fine-tuned to follow instructions (much later, if ever). |

Never call a model "intelligent" or "production-ready" just because it can emit text.

## Conventions

- CPU-only tests (CI has no GPU). GPU paths must be gated behind hardware detection.
- Checkpoints, datasets, logs stay **out of git** (`.gitignore`); record their existence/metadata in manifests instead.
- Config files in `config/` are the single source of truth for hyper-parameters.
- Scripts must work when run from the repository root: `python scripts/<name>.py`.
