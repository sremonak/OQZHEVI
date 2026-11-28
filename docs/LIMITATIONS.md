# OQZHEVI — Honest limitations report

*Part of Phase 10 (documentation & release). Every number here was
actually computed; nothing is a benchmark unless it says so.*

## What this project is (in one line)

A **small, experimental, from-scratch language model** (~5.3 M
parameters) trained on **this repository's own tiny corpus**, with
full honesty about every stage — and **no third-party pretrained model
anywhere, ever**.

## The facts (measured, not claimed)

| Fact | Value | Where it comes from |
|---|---|---|
| Parameters | **5,310,720** (fp32 ≈ 21 MB) | model config + checkpoint metadata |
| Vocab / context | **8192** tokens / **256** block size | `config/tokenizer.json`, `config/model_config.json` |
| Corpus | **79 documents, 12,214,301 bytes** (70/4/5 train/val/test) | `datasets/processed/manifest.json` |
| Bengali share | **1.61 %** of tokens (English-dominated) | manifest |
| Training | **5000/5000 steps**, free Colab T4, 3039.62 s; train loss 9.0585 → 3.5120, eval@5000 = 4.2269 | owner's Drive `train_log.jsonl` |
| Held-out test metrics | loss **4.1829** / ppl **65.56**; bn loss **2.4942** / ppl **12.11** (only **4096 tokens** — indicative); en loss **4.5307** / ppl **92.82** (237,824 tokens) | `eval_report.json` (Drive), `model_status=trained_to_schedule_completion` |
| Random baseline | ln(8192) ≈ **9.01** | math |

**All of the above are metrics on our own held-out split — NOT a
benchmark.** No external dataset, no leaderboard, no comparison model
has ever been run (by design; see `README.md` benchmark row: **None**).

## Limitations (read before using anything this model says)

1. **Tiny corpus (79 documents).** The model has a very narrow world
   view; most facts it "knows" come from a handful of files.
   Expect hallucinations — it generates plausible-looking text, not
   verified answers.
2. **Bengali is under-represented (1.61 % of tokens).** Bengali
   prompts may still yield English-heavy or mixed continuations. The
   `qa` template frames the prompt; it does **not** add knowledge.
3. **5.3 M parameters is small.** Incoherent continuations are
   normal (the Phase-8/9 demos show real, unedited output). This is
   not a general assistant and is not trying to be one.
4. **256-token context.** Long prompts are windowed (oldest tokens
   dropped) — the model literally forgets the beginning of long
   inputs.
5. **No instruction tuning / RLHF / safety filter.** It is a raw
   language model with a prompt template. Outputs are not reviewed,
   moderated, or safe for unsupervised public deployment.
6. **No benchmarks — ever.** We deliberately never ran external
   benchmarks; our numbers measure fit to our own corpus only.
7. **Bengali eval sample is tiny (4096 tokens).** The bn ppl 12.11 is
   indicative, not statistically strong.
8. **Free-tier constraints.** Training ran on free Colab (session
   limits) and artifacts live on the owner's Drive (quota applies).
   No paid resource is used or planned.
9. **Android path = copy-paste Colab cells.** There is no native app;
   the web chat (Phase 9) needs a running server (Colab tunnel dies
   with the session; a permanent free Space needs a free HF account).
10. **Web app is demo-grade.** One checkpoint in memory, no auth, no
    rate limits, no multi-user support.
11. **Weights are not in git** (see `ARTIFACTS_POLICY.md`). A fresh
    clone honestly says `MODEL NOT TRAINED YET` until a checkpoint is
    provided — that refusal is a feature, not a bug.
12. **Reproducibility is local.** Seeded generation is deterministic
    per environment (same seed → same text on the same machine);
    cross-hardware bitwise identity is not guaranteed.

## What would improve it (future work — NOT done, NOT claimed)

- More and more balanced data (especially Bengali) — the single
  biggest lever.
- Longer training / larger model / larger context — all blocked by
  free-tier compute, not by code.
- Instruction-tuning data and safety layers — never attempted here.
- External benchmarking — **deliberately out of scope** for this
  project's honesty policy.

## The bottom line

This repository proves an **end-to-end, honest, free-only pipeline**:
data → tokenizer → transformer → training → evaluation → chat, every
stage testable and every number sourced. The **model itself is small
and experimental**; treat its output as a curiosity, not a source of
truth.
