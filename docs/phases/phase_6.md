# Phase 6 — First real training run (hardware, safety, checkpoints, resume)

**Status: ✅ delivered (code + real partial CPU verification run); the full
5000-step schedule runs on the owner's free GPU via `docs/COLAB_TRAINING_BN.md`.**

## Goal

Turn the Phase-5 smoke loop into a real training system that: detects
hardware (measured, never assumed), estimates memory before allocating,
uses mixed precision only where it is safe (CUDA), accumulates gradients,
checkpoints regularly, resumes after interruption, and writes JSONL logs
as proof — all on free resources only.

## What was built

### 1. `oqzhevi/training/hardware.py` (new)
- `detect_hardware()` — measured: CPU count, RAM, CUDA devices, VRAM,
  free disk, torch/CUDA versions. No probing loop, no GPU waiting.
- `estimate_training_memory()` — **ESTIMATED** (never presented as
  measured) weights + optimizer states + activations for a given
  micro-batch and precision; scales linearly with batch size.
- `resolve_device_precision()` — CUDA → `auto` picks bf16 when the
  device supports it else fp16+GradScaler; **CPU always returns fp32**
  (mixed precision is never enabled without a GPU).
- `memory_verdict()` — compares estimate vs 90% of device capacity →
  `ok` / `marginal` / `insufficient` (with an explicit refusing reason).

### 2. `oqzhevi/training/loop.py` upgrades (Phase 5 core preserved)
- `precision` parameter: `fp16`/`bf16` wrapped in `torch.autocast`
  (CUDA only — the loop itself raises if mixed precision is requested
  on CPU), fp16 uses `GradScaler`; skipped-step count reported as
  `amp_skips` (honest, never hidden).
- `max_seconds` session guard: stops **safely** mid-schedule with
  `stop_reason="max_seconds"` and a final checkpoint — designed for
  Colab/Kaggle session limits and quotas.
- `ckpt_dir` mode: always updates `checkpoint_latest.pt`, writes
  `checkpoint_step{N}.pt` every `save_every_steps`, prunes to
  `keep_last` step-files (latest always kept).
- `resume_from` gains an honest missing-file error; result now reports
  actual `steps`, `stop_reason`, `amp_skips`, `precision`.

### 3. `scripts/train.py --train` (the Phase-6 mode)
Flow: measure hardware → resolve device/precision → estimate memory
(auto-lowers micro-batch if the estimate does not fit; refuses with
exit 4 if it still does not) → require the real corpus → auto-resume
from `checkpoint_latest.pt` → train → reload-verify → honest summary.

- **No GPU ⇒ refuses with exit 3** unless `--allow-cpu` is given
  (never starts a paid runtime; never loops waiting for a GPU).
- `--fixture` is refused with `--train` (synthetic data is smoke-only).
- `--max-steps N` is an **absolute target**: a resumed run trains only
  `N − current_step` and can never overrun the config schedule (5000).
- `--max-seconds` = the session guard from the loop.
- Summary distinguishes `SCHEDULE COMPLETE` (reached the config's 5000)
  from `TARGET REACHED`/`PARTIAL RUN` (anything less — "the model is
  PARTIALLY trained at best").
- Default invocation still **refuses** (accidental-run protection).

### 4. Docs & notebooks
- `docs/COLAB_TRAINING_BN.md` — step-by-step Bengali guide: free T4 GPU,
  no paid options, Drive checkpoints, auto-resume after disconnect,
  troubleshooting table, explicit "never do" list.
- `notebooks/04_train_oqzhevi.ipynb` — Phase-6 cells: checkpoint storage
  (Drive on Colab / `/kaggle/working` on Kaggle), the full `--train`
  cell, and a Bengali resume/verification note.
- README + roadmap updated with the measured results below.

## Real measured results (this sandbox, CPU, honest partial run)

Three real runs on the REAL corpus (79 docs / 3,047,957 train tokens),
all logged to `artifacts/logs/train_log.jsonl` (gitignored):

| run | mode | steps | loss | notes |
|-----|------|-------|------|-------|
| 1 | fresh `--max-steps 300` | 300 | **9.0575 → 5.4546** | start ≈ ln(8192)=9.01 ✓; reload verified |
| 2 | `--resume auto` → +350 | 650 | → **5.1828** | `resumed from … at step 300` in log |
| 3 | absolute target 700 | 700 | → **5.0507** | "50 steps this run (target 700, resumed from 650)" |

- **700 total steps, every loss finite**, eval @500 = 5.5392,
  total wall time 1413 s (599 + 713 + 101), CPU fp32, 2 cores / 3.8 GB.
- Checkpoints (63.8 MB each, gitignored): `checkpoint_latest.pt` +
  `checkpoint_step{500,650,700}.pt` (keep_last=3 pruned step300),
  each carrying `data_label=REAL_CORPUS`, `step`, `optimizer_state`.
- Every run's checkpoint was **reload-verified** (logits match the
  in-memory model) before the process exited 0.
- Hardware printed by the runs themselves: `cpu cores 2, ram 3.8 GB,
  gpu NONE`, memory estimate `0.357 GB → ok`.

### Full GPU run — owner's free Colab T4 (2026-11-28) ✅

The owner executed the notebook end-to-end on a free Colab T4 (python 3.13,
torch 2.14.1+cu130, 14.56 GB VRAM; memory estimate 0.77 GB → ok). Measured
from their Drive log (`oqzhevi_checkpoints/train_log.jsonl`), verbatim:

```
মোট রান : 1 | ধাপের রেকর্ড: 5000
শুরুর loss : 9.05846 @ step 1
শেষ loss  : 3.511999 @ step 5000
eval loss  : 4.226884 @ step 5000
run_end    : {'stop_reason': 'max_steps_reached', 'final_loss': 3.5119985342025757, 'elapsed_s': 3039.62}
চেকপয়েন্ট : ['checkpoint_latest.pt', 'checkpoint_step4000.pt', 'checkpoint_step4500.pt', 'checkpoint_step5000.pt']
সব loss finite: True | ৫০০০ পূরণ: True | loss কমেছে: True
```

- **5000/5000 steps in 3039.62 s (≈50.7 min, ≈0.61 s/step)** — the earlier
  "20–40 min" chat estimate was optimistic; the measured value is recorded
  here instead (estimate vs measurement, honestly distinguished).
- train loss 9.0585 → 3.5120; eval@5000 = 4.2269; all finite;
  `stop_reason=max_steps_reached`.
- One bug found and fixed during this run: the post-run reload verification
  built its probe tensor on CPU while the trained model sat on CUDA
  (device-mismatch crash → exit 1 AFTER training had finished). Fixed in
  `scripts/train.py` (device-aware probe + `loaded.to(device)`); CPU CI
  could not catch it, which is why the GPU run was the detector.

**Not claimed:** benchmarks or quality judgments — training reached
schedule completion (a fact proven by the log above); whether the model
is any good is Phase 7's job.

## Tests

- `tests/test_hardware_fulltrain.py` (new, 16 tests): detector fields,
  estimate scaling + "estimated" label, insufficient-verdict refusal,
  CPU-precision refusal (loop raises), unknown precision rejected,
  `max_seconds` guard stops with checkpoint, checkpoint rotation keeps
  last N + auto-resume continues the step counter, smoke still passes
  after the loop upgrade, CLI refusals (exit 3 no-GPU, exit 2 fixture,
  exit 2 missing corpus) and measured-hardware output.
- Honesty tests upgraded: full-run artifacts are now allowed **only**
  with `REAL_CORPUS` provenance, finite losses, `run_end`, and
  step ≤ config schedule; git must contain none of them.
- Default-refusal tests updated: the script now says it "requires
  --train" instead of "not implemented yet".

## How to reproduce

```bash
python scripts/train.py --train --allow-cpu \
  --max-steps 300 --micro-batch 8 --grad-accum 2 --warmup 50 --lr 1e-3
# later, continue:
python scripts/train.py --train --allow-cpu --max-steps 700 ...
```

Full GPU run (owner, free tier): see `docs/COLAB_TRAINING_BN.md`.

## What remains

1. Owner runs the 5000-step schedule on a free Colab T4 (`--train`,
   auto-resume, `--max-seconds` guard) → first `SCHEDULE COMPLETE`.
2. Phase 7 evaluation on that checkpoint → Phase 8 inference →
   Phase 9 web app → Phase 10 release.
