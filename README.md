# OQZHEVI AI

<p align="center"><b>Intelligence Beyond Limits</b></p>

OQZHEVI AI is an independent, open-source AI research project. The goal is to build a **small experimental language model trained from random initialization** — with its own tokenizer, model configuration, training pipeline, and evaluation suite — using **only genuinely free resources** (GitHub, Google Colab Free, Kaggle Notebooks Free, and other free services).

> The project's original description by its owner: *"This is my ai"*.

---

## ⚠️ Honest project status

| Item | Status (2026-11-28) |
|---|---|
| Repository, documentation, configuration files (Phase 1) | ✅ Complete |
| Transformer architecture + unit tests (Phase 2) | ✅ Complete — architecture exists and is unit-tested, but the weights are **randomly initialized and untrained** |
| Tokenizer & dataset pipeline (Phase 3) | ✅ Complete — 4 licensed sources (pinned SHAs), 79 docs / 12,214,301 bytes / 3,433,588 tokens measured; leak-free splits; byte-level BPE vocab 8192 (lossless) — **still no model training** |
| Colab & Kaggle notebooks (Phase 4) | ✅ Complete — 5 platform-adaptive notebooks + Bengali run instructions (`notebooks/README.md`); **no cloud session has been run yet** |
| CPU smoke training (Phase 5) | ✅ Complete — real-corpus CPU smoke ran here: 20 steps, loss **9.0584 → 6.6850**, eval 7.0024, checkpoint reload verified (log+ckpt gitignored). A pipeline proof — **not training** |
| **Model training** | ❌ **Not started — no model has been trained** |
| **Checkpoints / training logs** | ❌ **None exist for real training** (only gitignored 20-step smoke artifacts, labeled as such) |
| **Benchmark results** | ❌ **None — nothing has been measured** |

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
pytest tests/ -v                      # run the CPU test suite
```

---

## বাংলা নির্দেশনা — প্রকল্পের মালিকের জন্য

**ফেজ ১ যা শেষ হয়েছে:** রিপোজিটরির পুরো কাঠামো, ডকুমেন্টেশন (README, রোডম্যাপ, ফ্রি-রিসোর্স পরিকল্পনা) এবং কনফিগ ফাইল তৈরি হয়েছে। টেস্ট চালানো হয়েছে। **এখনো কোনো মডেল ট্রেইন হয়নি — কোনো চেকপয়েন্ট নেই, কোনো বেঞ্চমার্ক নেই।**

**এখন আপনাকে যা করতে হবে (একবারই, কোনো কোড লেখা লাগবে না):**

১. ফোনের ব্রাউজার বা GitHub অ্যাপে খুলুন: **https://github.com/sremonak/OQZHEVI**
২. উপরে **"Pull requests"** ট্যাবে চাপ দিন।
৩. **"Phase 1"** শিরোনামের পুল রিকোয়েস্টটি খুলুন।
৪. ফাইলগুলো একবার দেখুন, তারপর সবুজ **"Merge pull request"** বাটনে চাপ দিন → **"Confirm merge"**।
৫. এটুকুই — এখন কোনো কোলাব/ক্যাগল লগইন, কোনো ট্রেনিং বা অর্থ খরচ লাগবে না।

**পরবর্তী ধাপ:** এজেন্ট ফেজ ২ থেকে ট্রান্সফরমার আর্কিটেকচার ও টেস্ট তৈরি করবে। যখন গুগল কোলাবে ট্রেনিং শুরু করতে হবে, তখন বাংলায় ধাপে ধাপে সহজ নির্দেশনা দেওয়া হবে — কোনো বোঝা কাজ আপনাকে নিজে করতে হবে না।

## License

[MIT](LICENSE) — free to use, study, and share. Dataset licenses are recorded separately in [`datasets/manifest.json`](datasets/manifest.json).
