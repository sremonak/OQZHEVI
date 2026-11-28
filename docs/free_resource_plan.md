# Free-Resource Plan — OQZHEVI AI

This plan assumes **zero budget**, **one Android phone**, and **no PC**. Every service below has a free tier; paid upgrades are never required or used.

## Resource matrix

| Purpose | Service | Free tier (honest summary) | Known limits |
|---|---|---|---|
| Code hosting, CI, PRs | **GitHub** (this repo) | Unlimited public/private repos; Actions free quota | Private repos get 2,000 Actions minutes/month (free plan). Our CI runs CPU tests only, ~1–2 min/run — ample. |
| GPU training | **Google Colab Free** | Intermittent free GPU (typically T4-class, sometimes none) | Sessions disconnect (often ~30–120 min under load); GPU is **not guaranteed**; quotas reset periodically and change without notice; runtime may be recycled mid-run. Mitigations below. |
| GPU training (alt.) | **Kaggle Notebooks Free** | Weekly GPU quota (hours/week, accelerator-dependent), persistent output dataset | ~9–12 h max session; weekly quota exhausts; GPUs vary (P100/T4/L4-class). Same resume strategy as Colab. |
| Artifact storage | **Google Drive** (via Colab) / **Kaggle output** | 15 GB Drive (shared with Gmail); Kaggle output persists per notebook | Checkpoints must be small (tiny model ≈ tens of MB); keep only last N checkpoints. |
| Dataset hosting | **Hugging Face Datasets / official mirrors** (download only) | Free downloads | Must respect each dataset's license — recorded in `datasets/manifest.json`. |
| Model artifacts >100 MB | **GitHub Releases** or Drive | Free | Git LFS avoided unless proven necessary; never commit checkpoints to normal Git history. |

## Training strategy (resource-aware)

1. **Tiny first.** The shipped prototype config is ~5.3M parameters — trains on CPU and on any free GPU.
2. **Hardware detection before every run** — CPU/RAM/GPU/VRAM reported; if VRAM < estimate × safety margin, stop safely (no OOM crash loops).
3. **CPU smoke test (Phase 5)** — 20 steps on CPU proves the pipeline before any GPU minute is spent.
4. **Gradient accumulation** — emulate larger batches with small micro-batches that fit free GPUs.
5. **Mixed precision only when compatible** — fp16/bf16 on GPU only; never on CPU.
6. **Frequent checkpoints** — every N steps to Drive/Kaggle output, so a disconnect costs minutes, not hours.
7. **Resume from latest valid checkpoint** — sessions die often; training must restart where it stopped.
8. **No GPU-hunting loops** — if no free GPU is available, wait for the owner or fall back to CPU; never retry indefinitely, never start a paid runtime.
9. **Honest reporting** — training progress is claimed only from JSONL logs + checkpoint files that actually exist.

## What we will never do

- ❌ Pay for Colab Pro, Kaggle credits, OpenAI/Anthropic/other APIs, or any paid cloud GPU.
- ❌ Scrape websites against their terms of service.
- ❌ Put raw datasets, checkpoints, or secrets into Git.
- ❌ Report benchmarks that were not measured by `scripts/evaluate.py` on real data.

## Estimated timeline (best effort, GPU availability varies)

| Milestone | Phase | Estimate |
|---|---|---|
| Architecture + tests on CPU | 2 | 1 session |
| Tokenizer + dataset (small, licensed) | 3 | 1–2 sessions |
| Notebooks + CPU smoke test | 4–5 | 1 session |
| First real GPU training run | 6 | several interrupted sessions, resumed automatically |
| Evaluation + honest report | 7 | 1 session |
| Inference + web app + release | 8–10 | 2–3 sessions |

All estimates are planning guesses, not commitments — free-tier quotas and availability change without notice.
