# OQZHEVI AI

<p align="center"><b>Intelligence Beyond Limits</b></p>

OQZHEVI AI is an independent, open-source AI research project. The goal is to build a **small experimental language model trained from random initialization** — with its own tokenizer, model configuration, training pipeline, and evaluation suite — using **only genuinely free resources** (GitHub, Google Colab Free, Kaggle Notebooks Free, and other free services).

> The project's original description by its owner: *"This is my ai"*.

---

## ⚠️ Honest project status

Full details: **[`docs/LIMITATIONS.md`](docs/LIMITATIONS.md)** (what this model is and is not) · **[`docs/ARTIFACTS_POLICY.md`](docs/ARTIFACTS_POLICY.md)** (where weights/logs/numbers live)

| Item | Status (2026-11-28) |
|---|---|
| Repository, documentation, configuration files (Phase 1) | ✅ Complete |
| Transformer architecture + unit tests (Phase 2) | ✅ Complete — architecture exists and is unit-tested, but the weights are **randomly initialized and untrained** |
| Tokenizer & dataset pipeline (Phase 3) | ✅ Complete — 4 licensed sources (pinned SHAs), 79 docs / 12,214,301 bytes / 3,433,588 tokens measured; leak-free splits; byte-level BPE vocab 8192 (lossless) — **still no model training** |
| Colab & Kaggle notebooks (Phase 4) | ✅ Complete — 5 platform-adaptive notebooks + Bengali run instructions (`notebooks/README.md`); **no cloud session has been run yet** |
| CPU smoke training (Phase 5) | ✅ Complete — real-corpus CPU smoke ran here: 20 steps, loss **9.0584 → 6.6850**, eval 7.0024, checkpoint reload verified (log+ckpt gitignored). A pipeline proof — **not training** |
| Training-run safety & hardware layer (Phase 6) | ✅ Complete — measured hardware detection, memory estimate with safe-stop/refusal, fp16/bf16 **CUDA-only**, `--max-seconds` session guard, `checkpoint_latest.pt` + step checkpoints with keep-last pruning, auto-resume, honest `SCHEDULE COMPLETE` vs `PARTIAL` summaries, Bengali Colab guide (`docs/COLAB_TRAINING_BN.md`) |
| **Full 5000-step training** | ✅ **Complete — real run on the owner's free Colab T4 (2026-11-28): 5000/5000 steps, train loss 9.0585 → 3.5120, eval loss @5000 = 4.2269, `stop_reason=max_steps_reached`, elapsed 3039.62 s (≈50.7 min ≈ 0.61 s/step), every loss finite. No paid resource used |
| **Evaluation of the trained model** | ✅ **Measured on owner's free Colab T4 (2026-11-28), `model_status=trained_to_schedule_completion`: held-out **test loss 4.1829 / perplexity 65.56** (random baseline was ln 8192 ≈ 9.01); per-language **bn: loss 2.4942 / ppl 12.11** (only 4,096 tokens — indicative, tiny sample), **en: loss 4.5307 / ppl 92.82** (237,824 tokens). Report: `eval_report.json` on the owner's Drive. These are metrics on OUR corpus — **not a benchmark**, no external model compared |
| **Checkpoints / training logs** | ✅ Full run lives on the owner's Google Drive (`oqzhevi_checkpoints/train_log.jsonl` + `checkpoint_latest.pt` + `checkpoint_step{4000,4500,5000}.pt`, 63.8 MB each, `REAL_CORPUS` provenance) — **kept out of git by policy**. Local dev machine additionally holds gitignored partial-run artifacts (700 steps) and smoke artifacts |
| **Partial CPU verification run (Phase 6 dev)** | ✅ 700/5000 steps executed here on the real corpus: loss 9.0575 → 5.0507, 3 runs proving auto-resume (300→650→700), reload-verified, gitignored |
| **Inference (Phase 8)** | ✅ Complete — `scripts/generate.py`: one-shot `--prompt` + `--interactive` CLI chat, `--status` probe, seeded sampling; metadata header (step, data_label, model_status) printed before any output; **no checkpoint → `MODEL NOT TRAINED YET`, no third-party fallback ever**; notebook 05 gains a Phase-8 chat cell for the Drive checkpoint |
| **Web app (Phase 9)** | ✅ Complete — `app/main.py` FastAPI chat: responsive Bengali/English phone UI, history + per-turn seeds, loading/error states, permanent disclaimer + per-message `model_status`; honest HTTP 503 with `MODEL NOT TRAINED YET` (no third-party fallback); free deploy guide in `docs/DEPLOY_BN.md` |
| **Documentation & release (Phase 10)** | ✅ Complete — `docs/LIMITATIONS.md` (honest limitations report: 12 explicit limits + sourced facts), `docs/ARTIFACTS_POLICY.md` (git/Drive/release split, no weight binaries in releases), roadmap closed 10/10, tagged release **v1.0.0** with honest notes |
| **Benchmark results** | ❌ **None — and none will ever be run (by design).** The evaluation row above is held-out loss on **our own corpus** (sample sizes stated, `model_status` attached) — a training metric, **not a benchmark**, no external model or dataset compared. See `docs/LIMITATIONS.md` |

This project will **never** claim that training completed, or state benchmark numbers or dataset sizes, unless real training logs and saved checkpoints prove it.

## What "independent" means here

- **Random initialization** — OQZHEVI's final weights are trained from scratch, not taken from an existing pretrained model.
- **Own tokenizer** — trained on this project's own corpus (Bengali + English).
- **Own configuration, pipeline, and evaluation suite** — all versioned in this repository.
- **No hidden fallback** — the inference module will never silently substitute a third-party pretrained model.
- **Honest scale** — a tiny GPT-style decoder-only Transformer (millions of parameters, not billions). This is an experimental research model, **not** a competitor to commercial frontier AI systems.

## Repository structure

```
OQZHEVI/
├── README.md              ← you are here
├── LICENSE                ← MIT
├── CONTRIBUTING.md        ← how to contribute / branch flow
├── AGENTS.md              ← rules for AI agents working in this repo
├── requirements.txt
├── config/
│   ├── model_config.json      ← tiny prototype model hyper-parameters
│   └── training_config.json   ← optimizer, batch, checkpoint settings
├── oqzhevi/                ← the Python package
│   ├── model/               ← transformer, attention, embeddings, config
│   ├── tokenizer/
│   ├── data/
│   ├── training/
│   ├── evaluation/
│   └── inference/
├── scripts/
│   ├── prepare_dataset.py
│   ├── train_tokenizer.py
│   ├── train.py
│   ├── evaluate.py
│   └── generate.py
├── notebooks/              ← Colab / Kaggle workflows (filled in Phase 4)
├── datasets/               ← manifest + license records (no raw text in git)
├── tests/                  ← CPU-only unit tests (run in GitHub Actions CI)
├── docs/                   ← roadmap, free-resource plan, phase reports
└── .github/workflows/      ← free GitHub Actions CI (CPU tests)
```

## Free-resource training plan (summary)

1. **Develop & test here** on CPU with GitHub's free Actions CI (every push runs the unit tests).
2. **Train on Google Colab Free** (detect GPU/VRAM, tiny prototype first, checkpoints saved to Google Drive, resume after disconnects).
3. **Alternative: Kaggle Notebooks Free** (weekly GPU quota, artifacts saved to the Kaggle output area).
4. **Never** use a paid API, a paid cloud job, or an unattended loop hunting for GPUs.

Full details, including honest free-tier limits: [docs/free_resource_plan.md](docs/free_resource_plan.md).
Roadmap of all 10 phases: [docs/roadmap.md](docs/roadmap.md).

## Quickstart (developers)

```bash
git clone https://github.com/sremonak/OQZHEVI.git
cd OQZHEVI
pip install -r requirements.txt      # minimal install (pytest); PyTorch is needed only for model work
python scripts/train.py --check-config   # validate configs without training
python scripts/train.py --smoke --fixture  # CPU pipeline proof (Phase 5)
python scripts/generate.py --prompt "…" --checkpoint DIR  # chat (Phase 8; honest if no ckpt)
python scripts/train.py --train --allow-cpu  # FULL run — refuses without --train;
                                             # refuses without --allow-cpu when no GPU
pytest tests/ -v                      # run the CPU test suite
```

Full training on a **free GPU** (Colab/Kaggle), in Bengali, step by step:
[`docs/COLAB_TRAINING_BN.md`](docs/COLAB_TRAINING_BN.md).

---

## বাংলা নির্দেশনা — প্রকল্পের মালিকের জন্য

**এ পর্যন্ত যা সত্যিই হয়েছে (সব মাপা ফলাফল):**
- ফেজ ১–৬-এর কোড, টেস্ট ও ডকুমেন্টেশন সম্পন্ন।
- **পূর্ণ ট্রেইনিং সম্পন্ন (২০২৬-১১-২৮, আপনার ফ্রি Colab T4):** **৫০০০/৫০০০ ধাপ**, train loss **9.0585 → 3.5120**, eval loss @5000 = **4.2269**, সময় ৩০৩৯.৬২ সেকেন্ড (~৫১ মিনিট), সব loss finite। লগ ও চেকপয়েন্ট আপনার Google Drive-এ (`oqzhevi_checkpoints/`)।
- **কোনো বেঞ্চমার্ক এখনো নেই** — সেটা হবে ফেজ ৭-এ (প্রশিক্ষিত চেকপয়েন্ট ইভালুয়েট করে)।

**এখন আপনার করণীয় (কোনো কোড লেখা লাগবে না):**

১. ফোনের ব্রাউজার বা GitHub অ্যাপে খুলুন: **https://github.com/sremonak/OQZHEVI**
২. উপরে **"Pull requests"** ট্যাবে চাপ দিন → নতুন PR (Phase 6 completion / Phase 7) থাকলে সেটি খুলুন।
৩. সবুজ **"Merge pull request"** বাটনে চাপ দিন → **"Confirm merge"**।
৪. পরবর্তী ধাপ: এজেন্ট ফেজ ৭ (ইভালুয়েশন) তৈরি করবে — আপনাকে আর কিছু করতে হবে না।

## License

[MIT](LICENSE) — free to use, study, and share. Dataset licenses are recorded separately in [`datasets/manifest.json`](datasets/manifest.json).
