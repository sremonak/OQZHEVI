# OQZHEVI Notebooks — run everything from an Android phone

Five notebooks, all **platform-adaptive**: they detect Google Colab, Kaggle, or a local Python environment and behave accordingly. Run them **in order**. Everything used is free; no paid runtime or API is ever started.

| # | Notebook | What it does | Status |
|---|---|---|---|
| 01 | `01_environment_check.ipynb` | CPU/RAM/GPU/VRAM/disk detection, installs free deps, clones repo, honest hardware verdict | ✅ Phase 4 |
| 02 | `02_dataset_preparation.ipynb` | Downloads the 4 licensed sources, cleans/splits, prints **measured** statistics | ✅ Phase 4 |
| 03 | `03_tokenizer_training.ipynb` | Verifies the shipped BPE (vocab 8192, lossless) + optional retrain (~15 s) | ✅ Phase 4 |
| 04 | `04_train_oqzhevi.ipynb` | Hardware recap, builds the model from **random weights**, fresh-init loss sanity, **Phase-5 CPU smoke cell** (skips honestly if dataset missing), **Phase-6 full-training cells** (Drive/Kaggle checkpoint storage + `--train` with auto-resume and safe session stop; Bengali resume notes) | ✅ smoke + full-train cells |
| 05 | `05_model_evaluation.ipynb` | Honest no-checkpoint fallback + **Phase-7 evaluation cells**: Drive checkpoint → `evaluate.py` (held-out loss/ppl, bn/en loss, seeded generation + repetition, curves) → `eval_report.json` with `model_status` | ✅ Phase 7 · **Phase-8 chat cell** (`generate.py --template qa`, editable PROMPT) | ✅ Phase 7 + 8 |

## Google Colab (recommended for the owner)

1. Open GitHub → `notebooks/` → click the notebook → the Colab link pattern is
   `https://colab.research.google.com/github/sremonak/OQZHEVI/blob/main/notebooks/01_environment_check.ipynb`
   (substitute the notebook name for 02–05).
2. Menu **Runtime → Run all** (or play each cell one by one).
3. Colab gives CPU by default; a free GPU appears when available: **Runtime → Change runtime type → GPU**. Free GPUs are **not guaranteed** — notebook 01 tells you honestly what you have.

**বাংলা:** কোলাবে লিংক খুলে **Runtime → Run all** চাপুন। GPU ছাড়াও প্রথম তিনটি নোটবুক চলবে। GPU দরকার হলে Runtime মেনু থেকে GPU সিলেক্ট করুন — ফ্রি লিমিট থাকে, কোনো টাকা লাগবে না।

## Kaggle Notebooks

1. Kaggle → Code → **New notebook** → (Import) from this GitHub repository/notebook URL, or upload the `.ipynb` file (phone browser supports upload).
2. **Important:** Settings → **Internet → ON** (needed to clone the repo and download sources). The notebook prints Bengali instructions if this is off.
3. Choose GPU (T4/P100 free tier) in Settings if available; weekly GPU-hour quota applies.
4. Outputs/artifacts: save under `/kaggle/working` (persists per notebook). Raw datasets land in `/kaggle/working` too via the shared pipeline.

**বাংলা:** ক্যাগলে নোটবুক আপলোড বা ইম্পোর্ট করুন, **Settings → Internet → ON** করুন (বাংলায় বার্তা দেখাবে না হলে), তারপর Run। ফ্রি GPU কোটা সপ্তাহে সীমিত — তাই ট্রেনিং ফেজে চেকপয়েন্ট বারবার সেভ করার ব্যবস্থা আছে।

## Honest status rules baked into every notebook

- Cells print **measured** numbers only (dataset sizes, token counts, losses actually computed).
- Notebook 04 refuses to pretend a training loop exists before Phases 5–6.
- Notebook 05 prints **"MODEL NOT TRAINED YET"** until a real checkpoint exists.
- No cell ever installs paid services, requests paid runtimes, or loops waiting for a GPU.

## Free-tier limits (honest)

- **Colab:** sessions disconnect (often 30–120 min under load); GPU availability varies; quotas reset periodically.
- **Kaggle:** ~9–12 h max session, weekly GPU quota.
- Design response: tiny ~5.3 M-param model, frequent checkpoints (Phase 6), resume-after-disconnect (Phase 6).
