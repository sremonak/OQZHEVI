# Phase 8 — Inference: CLI chat on the trained checkpoint

**Status: ✅ delivered (engine + CLI chat + tests + notebook cell); the
owner's chat session against the Drive checkpoint happens in Colab
(notebook 05 Phase-8 cell).**

## Goal

Talk to the trained OQZHEVI checkpoint from the command line (and
notebooks) with temperature/top-k sampling — while every entry point
keeps the honesty rules: "model not trained yet" without a checkpoint,
**no third-party fallback ever**, metadata printed before any output.

## What was built

### `oqzhevi/inference/engine.py`
- `resolve_checkpoint` — accepts a file **or** a directory (uses
  `checkpoint_latest.pt` inside it).
- `inference_status` — cheap availability probe that never raises:
  returns `available`, an honest `reason` (incl. `MODEL NOT TRAINED
  YET … no third-party fallback exists`), and `model_status`
  (`not_a_trained_model` for missing/corrupt/synthetic checkpoints).
- `load_for_inference` — loads **project checkpoints only** (the loader
  refuses foreign weights in `transformer.py`); honest
  `FileNotFoundError`s for missing checkpoint/tokenizer; resolves
  device (`auto` → cuda if present else cpu).
- `InferenceEngine.header` — provenance every CLI must print first:
  checkpoint path, step, data_label, `model_status`, parameter count,
  block size, device, and the honesty note ("Experimental model …
  Not a benchmark, not a commercial assistant, and NO third-party
  pretrained model is involved").
- `complete` — seeded (`torch.manual_seed`) temperature/top-k
  autoregressive sampling; returns only the NEW tokens' text plus
  provenance (`model_status`, `step`, `seed`). Same inputs → same text.
  Long prompts are safe (the model windows them to `block_size`).

### `scripts/generate.py` (the CLI)
- one-shot: `python scripts/generate.py --prompt "…" [--template qa]`
- interactive chat: `--interactive` (commands `quit`/`exit`; seed
  advances per turn so conversation is varied but reproducible)
- `--status` — availability probe only (exit 0/1), loads no weights
- no checkpoint → **exit 1, `MODEL NOT TRAINED YET`, "No third-party
  model will be used as a fallback"**, and never any `generated:` text
- every successful run: metadata header → text → footer
  `[model_status=… | step=… | seed=… | experimental output — not a benchmark]`

### Notebook 05 — Phase-8 chat cell
Drive checkpoint → `generate.py --template qa` with an editable
`PROMPT` variable; honest `MODEL NOT TRAINED YET` fallback preserved.

### FastAPI
Deferred **on purpose**: roadmap marks it optional; Phase 9 (web app)
will need its own serving layer anyway. Phase 8 ships the engine +
CLI, which that layer will reuse.

## Measured local demo (honest)

Against the local 20-step `REAL_CORPUS` smoke checkpoint
(`model_status=partially_trained`): header printed correctly, output is
expectedly incoherent (a 20-step model), footer label present — the
machinery works on real artifacts without inventing anything. The
trained 5000-step model's chat happens on the owner's Colab/Drive.

## Tests (`tests/test_inference.py`, 16 tests)

Status probes (missing/trained/synthetic/corrupt), honest load errors,
seed-identical completions, output bounds, empty/zero-arg refusals,
>block_size prompt safety, qa-template framing + unknown-style
rejection, engine header provenance, CLI: refusal without checkpoint
(no `generated:` output), `--status` exit codes, metadata-header-
before-text ordering, CLI cross-run reproducibility, argument errors,
interactive chat via stdin (`quit` ends), and "never fabricates"
(forbidden phrases absent).

**Suite: 228 passed** (after this phase; CI re-verifies).

## Honesty invariants maintained
- No checkpoint → no output, honest reason, exit 1.
- Synthetic checkpoints are refused at status level
  (`not_a_trained_model`).
- Output always carries `model_status` + step + seed + experimental
  label; no benchmark/quality claims anywhere.

## What remains
1. Owner runs the Phase-8 chat cell in Colab against the Drive
   checkpoint (Bengali prompts) — optional but fun proof.
2. Phase 9 web application → Phase 10 documentation & release.
