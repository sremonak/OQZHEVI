# Contributing to OQZHEVI AI

Thanks for helping with this independent AI research project. The golden rule:
**everything must be honest and reproducible.**

## Ground rules

1. **No fabricated results.** Never report training progress, benchmarks, dataset sizes, or parameter counts that are not backed by real logs, real files, or a real test run.
2. **No secrets.** Never commit API keys, tokens, passwords, cookies, `.env` files, or private user data.
3. **Free resources only.** No paid APIs, paid cloud jobs, or proprietary dependencies.
4. **Open licenses.** Code under MIT; datasets must be public-domain or permissively licensed, recorded in `datasets/manifest.json` with source + license.
5. **Small, verifiable phases.** Follow the phase list in [docs/roadmap.md](docs/roadmap.md). Finish a phase with tests passing before starting the next.

## Branch & pull-request flow

1. Create a working branch from `main` (never commit directly to `main`).
2. Inspect existing files before editing — do not overwrite working code unnecessarily.
3. Run the test suite locally: `pytest tests/ -v` (must pass; CI also runs it).
4. Open a Pull Request describing:
   - what changed and why,
   - which tests were run and their **real** output,
   - known limitations / what remains incomplete.
5. After merge, update the relevant phase report in `docs/phases/`.

## Code conventions

- Python 3.10+, standard library first; third-party deps must be free & open-source.
- Type hints on public functions; docstrings state purpose and status.
- Tests must run on **CPU only** (GitHub Actions free tier has no GPU).
- Keep large files (checkpoints, datasets, tokenizer corpora) **out of git** — see `.gitignore`. Use GitHub Releases / Google Drive / Kaggle datasets for artifacts.

## Reporting (for AI agents)

After every phase, report in **Bengali**: what was completed, files changed, tests executed with real results, errors & fixes, what remains, whether the model has actually been trained, and the exact next action for the owner.
