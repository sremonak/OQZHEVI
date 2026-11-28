# Phase 2 Report — Transformer architecture & unit tests

**Date:** 2026-11-28
**Branch:** `arena/5c2691a3-oqzhevi` → PR to `main` (Phase 1 PR merged first)
**Model trained?** ❌ **NO — the architecture exists, but weights are randomly initialized and untrained. No checkpoints, logs, or benchmarks exist.**

## What was completed

1. **`oqzhevi/model/attention.py`** — `CausalSelfAttention`: fused QKV projection, multi-head split, scaled dot-product attention, causal (lower-triangular) mask as a non-persistent buffer, attention + residual dropout.
2. **`oqzhevi/model/embeddings.py`** — `TokenEmbedding`, `PositionalEmbedding` (learned, GPT-2 style), `InputEmbeddings` (sum + dropout, block_size length guard).
3. **`oqzhevi/model/transformer.py`** —
   - `FeedForward` (n_embd → 4·n_embd → n_embd, GELU),
   - `Block` (pre-LayerNorm residuals around attention and MLP),
   - `OQZHEVIModel` (embeddings → N blocks → final LN → LM head with optional weight tying),
   - GPT-2-style **random** init: `normal(0, 0.02)` everywhere, attention output projections scaled by `0.02/√(2·n_layer)`,
   - `forward(idx, targets)` with autoregressive cross-entropy loss,
   - `generate()` with **temperature** (≤0 = greedy) and **top-k** sampling,
   - `save_checkpoint()` / `load_checkpoint()` — refuses files that are not OQZHEVI checkpoints (no third-party weights possible).
4. **`tests/test_transformer.py`** — 24 new tests: shapes, causality (model- and attention-level), exact parameter accounting, random-init variance, weight tying, gradient flow to every parameter, **tiny-batch overfit proof the model can learn**, generation (shapes, determinism, seeded reproducibility, top-k=1 ≡ greedy), checkpoint round-trip + foreign-file rejection, forbidden-pattern scan (`from_pretrained`, `hf_hub`, `huggingface`, `download(` must not appear in model source).
5. **Honest-status test updated**: previously it asserted the stub raised `NotImplementedError`; now it asserts weights differ across seeds **and that no `.pt`/`.ckpt` artifact exists anywhere in the repo**.
6. **CI updated**: GitHub Actions now installs the CPU-only torch wheel (free-tier friendly) and runs all tests.
7. **Bug found & fixed by the tests**: `ModelConfig.estimate_num_params()` overcounted LayerNorm parameters when `bias=false` (counted biases that don't exist). Estimate now matches the real model **exactly**.

## Files created or changed

```
NEW  oqzhevi/model/attention.py      (real implementation)
NEW  oqzhevi/model/embeddings.py     (real implementation)
NEW  oqzhevi/model/transformer.py    (real implementation + checkpoint save/load)
NEW  tests/test_transformer.py       (24 tests)
NEW  docs/phases/phase_2.md          (this file)
EDIT oqzhevi/model/config.py         (parameter-estimate bug fix, bias-aware)
EDIT tests/test_honest_status.py     (stub test → untrained-artifact test)
EDIT .github/workflows/ci.yml        (install CPU torch)
EDIT README.md, docs/roadmap.md      (Phase 2 status)
```

## Tests executed (real output)

```
$ python3 -m pytest tests/ -v
============================== 89 passed in 3.94s ==============================
```

Key measured facts (real runs in this sandbox, not estimates):

```
shipped config actual params : 5,310,720
config estimate              : 5,310,720   (exact match)
overfit demo (CPU, 150 steps): loss 4.864 -> 0.010
causality test               : positions <12 bit-identical when tokens >=12 change
checkpoint round-trip        : loaded model produces identical logits (atol 1e-6)
```

## Errors and fixes

1. **`test_parameter_count_matches_estimate` failed** (actual 108,864 vs estimated 109,184; Δ=320) → root cause: estimate assumed LayerNorm always has 2·d parameters, but with `bias=false` each LN has only weight (d). Fixed `estimate_num_params()` to be bias-aware; parameter counts now match **exactly** for tied/untied heads and both bias settings.
2. **`test_weights_are_random_and_differ_across_seeds` failed** (std 0.0575 > 0.05) → root cause: the test concatenated LayerNorm weights (initialized to 1.0) into the std calculation. Fixed the test to consider only matrix (ndim ≥ 2) parameters.
3. Minor: `torch` emitted a "Failed to initialize NumPy" warning → installed `numpy` (already in requirements.txt).
4. First run after fixes: **89 passed**, no warnings.

## What remains incomplete

- Tokenizer & dataset pipeline (Phase 3), Colab/Kaggle notebooks (Phase 4), CPU smoke training as a script (Phase 5), real GPU training (Phase 6), evaluation (Phase 7), inference (Phase 8), web app (Phase 9), release (Phase 10).
- **The model has NOT been trained on any dataset.** Its outputs right now are noise from random weights; the overfit test proves only that the architecture *can* learn one memorized batch on CPU.

## Next action for the owner

Merge the Phase 2 pull request on GitHub ("Merge pull request" → "Confirm merge"). Then Phase 3 (tokenizer + dataset) begins — no Colab/Kaggle login needed yet.
