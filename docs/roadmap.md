# OQZHEVI AI — Roadmap (10 Phases)

Every phase ends with: passing tests → commit → PR → honest Bengali report to the owner.
Status legend: ✅ done · ⏳ not started · ⛔ blocked (needs owner action)

| Phase | Goal | Key deliverables | Status |
|---|---|---|---|
| **1** | Repository inspection & project setup | Structure, README, LICENSE, configs, package skeleton, free-resource plan, CI | ✅ Done (2026-11-28) |
| **2** | Transformer architecture & unit tests | `transformer.py`, `attention.py`, `embeddings.py`, forward-pass & causality tests, parameter-count test | ✅ Done (2026-11-28) |
| **3** | Tokenizer & dataset pipeline | BPE tokenizer trained on own corpus; licensed Bengali+English data; manifest with real sizes; leak-free splits | ✅ Done (2026-11-28) |
| **4** | Colab & Kaggle notebooks | 5 notebooks (env check → dataset → tokenizer → train → evaluate) runnable from an Android browser | ✅ Done (2026-11-28) |
| **5** | CPU smoke tests | Few-step training run on CPU proving finite decreasing loss; checkpoint save/load test | ✅ Done (2026-11-28) |
| **6** | First real training run | Hardware detection, memory estimate + safe-stop, CUDA-only mixed precision, checkpoints (Drive/Kaggle paths), auto-resume, JSONL proof logs; **full run COMPLETED on owner's free Colab T4: 5000/5000 steps, loss 9.0585 → 3.5120, eval@5000 = 4.2269, 3039.62 s**; Bengali Colab guide | ✅ Done (2026-11-28) |
| **7** | Checkpoint validation & evaluation | Held-out loss/ppl (overall + bn/en), seeded generation + repetition checks, train-vs-val curves from logs, reproducible metrics, `model_status` labelling; local end-to-end run measured (test loss 7.0977 on a 20-step fixture, honestly labelled); trained-model report = notebook 05 on Colab; **measured: test loss 4.1829 / ppl 65.56 (bn 2.4942/12.11 indicative, en 4.5307/92.82)** | ✅ Done (2026-11-28) |
| **8** | Inference API | `oqzhevi.inference` engine (project-only loading, seeded temperature/top-k), CLI chat (`generate.py --interactive/--prompt`, `--status`), metadata header (step/data_label/model_status) before every output, "not trained yet" refusal with no third-party fallback; FastAPI deferred to Phase 9 | ✅ Done (2026-11-28) |
| **9** | Web application | ✅ FastAPI chat page (`app/main.py`): responsive BN/EN UI, session history with per-turn seeds, loading/error states, permanent experimental disclaimer + per-message `model_status` metadata; `/api/status` probe; no-checkpoint → honest HTTP 503 (never fabricated text); deploy guide `docs/DEPLOY_BN.md` (free Colab tunnel / HF Space) | ✅ Done (2026-11-28) |
| **10** | Documentation & release | ✅ `docs/LIMITATIONS.md` (measured-facts table + 12 explicit limitations), `docs/ARTIFACTS_POLICY.md` (git vs Drive vs release), README final pass (benchmark row fixed: None by design), tagged release `v1.0.0` with honest notes (source archive only, no weight binaries) | ✅ Done (2026-11-28) |

## Rules that never change

- Random initialization only — no pretrained weights as OQZHEVI's model or hidden fallback.
- Free resources only; no paid API or paid cloud job.
- No claim of training/benchmarks without real logs + checkpoints.
- Owner instructions are always given in simple Bengali when manual action is needed.
