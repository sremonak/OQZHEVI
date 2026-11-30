---
title: OQZHEVI Chat
emoji: 🤖
colorFrom: indigo
colorTo: blue
sdk: docker
pinned: false
license: mit
---

![OQZHEVI banner](banner.png)

# OQZHEVI Chat — ছোট প্রায়োগিক মডেল, সৎ লেবেলসহ

**English:** A small (~5.3 M parameter), experimental, from-scratch
language model — trained on this project's own tiny corpus, **no
third-party pretrained model anywhere**. Type in Bengali or English;
every reply carries `model_status · step · seed` metadata and an
experimental disclaimer.

**বাংলা:** একটি ছোট (~৫৩ লাখ প্যারামিটার), প্রায়োগিক, সম্পূর্ণ
নিজস্ব ভাষা-মডেল — এই প্রকল্পের নিজের কর্পাসে প্রশিক্ষিত; **কোনো
তৃতীয়-পক্ষের pretrained মডেল নেই**। বাংলা বা ইংরেজিতে লিখুন; প্রতিটি
উত্তরে `model_status · step · seed` ও প্রায়োগিক-সতর্কতা থাকবে।

## ⚠️ Honest status / সৎ অবস্থা

| | |
|---|---|
| Model | 5,310,720 params · vocab 8192 · context 256 · fp32 ≈ 21 MB |
| Training | 5000/5000 steps, free Colab T4 (2026-11-28), `model_status=trained_to_schedule_completion` |
| Held-out metrics | test loss 4.1829 / ppl 65.56; bn 2.4942 / 12.11 (**4096 tokens — indicative**); en 4.5307 / 92.82 (237,824 tokens) |
| Benchmarks | **None — and none will ever be run (by design).** Metrics above are on our own corpus, **not a benchmark** |

**Continuations can be incoherent** — this is a small experimental
model, not a commercial assistant. Full list of limits:
[`docs/LIMITATIONS.md`](https://github.com/sremonak/OQZHEVI/blob/main/docs/LIMITATIONS.md).

## যেভাবে কাজ করে / How it works

- Server = this repo's FastAPI app (`app/main.py`) + `oqzhevi.inference`
  engine — **project checkpoints only**.
- **No checkpoint uploaded yet?** Every request answers honestly:
  HTTP 503 `MODEL NOT TRAINED YET` + *"No third-party model will be used
  as a fallback"* — that refusal is intentional, never a fallback.
- Checkpoint upload is a one-time, owner-only step (21 MB file from the
  owner's Drive — see `docs/DEPLOY_BN.md` Path B).

## Limits (summary)

Tiny corpus (79 docs, Bengali 1.61 %) · 5.3 M params → expect
hallucination/incoherence · 256-token window · no instruction tuning,
no safety filter · free-tier only. **Never use outputs as facts.**

## Hosting note (2026-11-28)

Hugging Face requires a **PRO (paid)** subscription to host Docker or
Gradio Spaces on free cpu-basic (API returns `402 Payment Required`);
only Static Spaces remain free. This kit therefore **is not deployed by
default** — the project uses **no paid resources, ever**. The files
stay ready for a PRO-enabled deployment; the free chat path is the
Colab tunnel (`docs/DEPLOY_BN.md` Path A) and the free model file
lives in a Model repo (Path B, part 1).

## License

Code: [MIT](https://github.com/sremonak/OQZHEVI/blob/main/LICENSE).
Dataset licenses recorded in the project's `datasets/manifest.json`.
