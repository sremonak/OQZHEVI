#!/usr/bin/env python3
"""OQZHEVI training entry point.

Modes:
  --check-config   validate config files, train nothing, exit 0.
  --smoke          Phase 5: CPU-only smoke test (few steps, pipeline proof).
  --train          Phase 6: FULL training run — hardware detection, memory
                   estimate & safe-stop, mixed precision on CUDA only,
                   frequent checkpoints (latest + step files, keep-last),
                   auto-resume, JSONL logs, session time guard.
                   Requires explicit opt-in: refuses to run without
                   --allow-cpu when no GPU is present (never starts paid
                   runtimes; never loops waiting for a GPU).
  (default)        refuse honestly (accidental-run protection).

Usage:
    python scripts/train.py --check-config
    python scripts/train.py --smoke [--fixture]
    python scripts/train.py --train                      # Colab/Kaggle GPU
    python scripts/train.py --train --allow-cpu          # CPU fallback (slow)
    python scripts/train.py --train --resume auto        # default behaviour
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python scripts/train.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oqzhevi.model.config import load_configs  # noqa: E402


# ====================================================================== #
# --smoke (Phase 5)
# ====================================================================== #
def _run_smoke(args: argparse.Namespace) -> int:
    import torch

    from oqzhevi.model.transformer import OQZHEVIModel
    from oqzhevi.tokenizer import OqzheviTokenizer
    from oqzhevi.training import load_token_ids, synthetic_token_ids, train_loop

    model_cfg, train_cfg = load_configs(args.model_config, args.training_config)

    if args.fixture:
        data_label = "SYNTHETIC_FIXTURE (patterned random tokens — NOT real training data)"
        tokens = synthetic_token_ids(model_cfg.vocab_size, n_tokens=100_000, seed=0)
        eval_tokens = None
    else:
        corpus = Path(args.corpus)
        if not corpus.is_file():
            print(
                f"ERROR: corpus not found: {corpus}\n"
                "Run `python scripts/prepare_dataset.py` first (or use "
                "--fixture for a synthetic pipeline check that trains on "
                "nothing real).",
                file=sys.stderr,
            )
            return 2
        tokenizer = OqzheviTokenizer.from_file(train_cfg.tokenizer["path"])
        data_label = f"REAL_CORPUS {corpus}"
        tokens = load_token_ids(corpus, tokenizer)
        val_path = corpus.parent / "val.txt"
        eval_tokens = load_token_ids(val_path, tokenizer) if val_path.is_file() else None

    max_steps = args.max_steps or int(train_cfg.hardware.get("cpu_smoke_test_steps", 20))
    micro_batch = args.micro_batch
    grad_accum = args.grad_accum
    warmup = min(5, max(0, max_steps // 4))
    base_lr = args.lr

    print("=" * 70)
    print("OQZHEVI CPU SMOKE TEST (Phase 5)")
    print(" device        : cpu (forced)")
    print(f" data          : {data_label}")
    print(f" steps         : {max_steps}  (micro_batch={micro_batch} x "
          f"grad_accum={grad_accum} = effective {micro_batch * grad_accum})")
    print(f" lr/warmup     : {base_lr} / {warmup} steps")
    print(f" checkpoint to : {args.ckpt}")
    print(f" log to        : {args.log}")
    print(" This is a pipeline proof — NOT a real training run.")
    print("=" * 70)

    torch.manual_seed(train_cfg.seed)
    model = OQZHEVIModel(model_cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model         : {n_params:,} parameters (random init)")

    result = train_loop(
        model,
        train_cfg,
        tokens,
        device="cpu",
        max_steps=max_steps,
        micro_batch=micro_batch,
        grad_accum=grad_accum,
        base_lr=base_lr,
        warmup_steps=warmup,
        seed=train_cfg.seed,
        log_path=Path(args.log),
        ckpt_path=Path(args.ckpt),
        save_every=max(max_steps, 1),
        eval_every=max(max_steps, 1) if eval_tokens is not None else 0,
        eval_tokens=eval_tokens,
        eval_batches=2,
        resume_from=(Path(args.resume)
                     if args.resume and args.resume not in ("auto", "never")
                     else None),
        data_label=data_label,
        precision="fp32",
    )

    reload_ok = False
    if result["ckpt_path"]:
        from oqzhevi.model.transformer import OQZHEVIModel as M
        trained_model = result["model"]  # may be a rebound (resumed) model
        loaded, cfg2, payload = M.load_checkpoint(result["ckpt_path"])
        loaded.eval()
        trained_model.eval()
        x = torch.randint(0, model_cfg.vocab_size, (1, 16))
        with torch.no_grad():
            a, _ = trained_model(x)
            b, _ = loaded(x)
        reload_ok = bool(torch.allclose(a, b, atol=1e-6))
        print(f"checkpoint reload verified: {reload_ok} "
              f"(step {payload['metadata'].get('step')}, "
              f"data_label {payload['metadata'].get('data_label')!r})")

    print("-" * 70)
    print(f"first loss    : {result['first_loss']:.4f}")
    print(f"final loss    : {result['final_loss']:.4f}")
    if result["final_eval_loss"] is not None:
        print(f"eval loss     : {result['final_eval_loss']:.4f}")
    print(f"all finite    : {result['all_finite']} | decreased: {result['decreased']} "
          f"| elapsed: {result['elapsed_s']}s")
    print(f"log           : {result['log_path']}")
    print(f"checkpoint    : {result['ckpt_path']}")

    ok = result["all_finite"] and result["decreased"] and reload_ok
    if ok:
        print("SMOKE TEST PASSED: the training pipeline works on CPU.")
        print("Status remains: model NOT trained (a few smoke steps are not training).")
        return 0
    print("SMOKE TEST FAILED: "
          f"finite={result['all_finite']} decreased={result['decreased']} "
          f"reload={reload_ok}", file=sys.stderr)
    return 1


# ====================================================================== #
# --train (Phase 6)
# ====================================================================== #
def _run_train(args: argparse.Namespace) -> int:
    import torch

    from oqzhevi.model.transformer import OQZHEVIModel
    from oqzhevi.tokenizer import OqzheviTokenizer
    from oqzhevi.training import load_token_ids, train_loop
    from oqzhevi.training.hardware import (
        detect_hardware,
        estimate_training_memory,
        memory_verdict,
        resolve_device_precision,
    )

    model_cfg, train_cfg = load_configs(args.model_config, args.training_config)

    if args.fixture:
        print("ERROR: --train only runs on the REAL corpus; --fixture is for "
              "--smoke (CI) only.", file=sys.stderr)
        return 2

    # ---- 1. hardware (measured) ---------------------------------------
    hw = detect_hardware()
    device, precision, _ = resolve_device_precision(
        args.precision or train_cfg.precision.get("training", "auto"), hw
    )
    print("=" * 70)
    print("OQZHEVI FULL TRAINING (Phase 6)")
    print(" HARDWARE (measured):")
    print(f"   cpu cores     : {hw['cpu_count']}")
    print(f"   ram           : {hw['ram_gb']} GB" if hw["ram_gb"] else "   ram           : unknown")
    print(f"   gpu           : {hw['gpu_name']}" if hw["gpu_name"] else "   gpu           : NONE")
    print(f"   vram          : {hw['vram_gb']} GB" if hw["vram_gb"] else "   vram          : n/a")
    print(f"   disk free     : {hw['disk_free_gb']} GB" if hw["disk_free_gb"] else "   disk free     : unknown")

    # ---- 2. device policy (never loops for a GPU) ---------------------
    if device == "cpu":
        if not args.allow_cpu:
            print(
                "STOP: no CUDA GPU detected. Full training on CPU would take "
                "hours on this machine.\n"
                "  • On Colab: Runtime → Change runtime type → GPU, then re-run "
                "(see docs/COLAB_TRAINING_BN.md — বাংলা নির্দেশনা সেখানে আছে)।\n"
                "  • On Kaggle: Settings → GPU.\n"
                "  • To run anyway on CPU (slow, honest fallback): add --allow-cpu\n"
                "No paid runtime will be started; no GPU-wait loop is running.",
                file=sys.stderr,
            )
            return 3
        print(" NOTE          : running on CPU (--allow-cpu) — slow fallback, "
              "fp32 only (mixed precision is CUDA-only).")

    # ---- 3. memory estimate & safe-stop -------------------------------
    micro = args.micro_batch or int(train_cfg.batch["micro_batch_size"])
    grad_accum = args.grad_accum or int(train_cfg.batch["grad_accum_steps"])
    while True:
        est = estimate_training_memory(model_cfg, micro, precision, grad_accum)
        verdict = memory_verdict(est["total_bytes"], hw, device)
        if verdict["status"] == "insufficient" and micro > 1:
            new_micro = max(1, micro // 2)
            print(f" memory        : ESTIMATE {est['total_gb']} GB -> {verdict['status']} "
                  f"({verdict['reason']}); lowering micro_batch {micro} -> {new_micro}")
            micro = new_micro
            continue
        break
    print(f" memory        : ESTIMATED need {est['total_gb']} GB "
          f"({verdict['capacity_name']} capacity {verdict['capacity_gb']} GB) "
          f"-> {verdict['status']}")
    if verdict["status"] == "insufficient":
        print(f" STOP (safe)   : {verdict['reason']}", file=sys.stderr)
        return 4

    # ---- 4. data (real corpus required) -------------------------------
    corpus = Path(args.corpus)
    if not corpus.is_file():
        print(f"ERROR: corpus not found: {corpus} — run scripts/prepare_dataset.py first.",
              file=sys.stderr)
        return 2
    tokenizer = OqzheviTokenizer.from_file(train_cfg.tokenizer["path"])
    data_label = f"REAL_CORPUS {corpus}"
    print(f" data          : {data_label} (tokenizing…)")
    tokens = load_token_ids(corpus, tokenizer)
    val_path = corpus.parent / "val.txt"
    eval_tokens = load_token_ids(val_path, tokenizer) if val_path.is_file() else None
    print(f" tokens        : {len(tokens):,} train ids"
          + (f", {len(eval_tokens):,} val ids" if eval_tokens is not None else ""))

    # ---- 5. run settings ---------------------------------------------
    warmup = args.warmup if args.warmup is not None else int(train_cfg.schedule["warmup_steps"])
    base_lr = args.lr if args.lr is not None else float(train_cfg.optimizer["lr"])
    out_dir = Path(args.out_dir or train_cfg.checkpoint["out_dir"])
    log_path = Path(args.log or train_cfg.logging["log_path"])
    save_every = int(train_cfg.checkpoint["save_every_steps"])
    keep_last = int(train_cfg.checkpoint.get("keep_last", 3))

    # auto-resume
    resume_from = None
    latest = out_dir / "checkpoint_latest.pt"
    if args.resume == "auto" and latest.is_file():
        resume_from = latest
    elif args.resume not in (None, "", "auto", "never") and args.resume != "never":
        cand = Path(args.resume)
        if not cand.is_file():
            print(f"ERROR: --resume file not found: {cand}", file=sys.stderr)
            return 2
        resume_from = cand
    if args.resume == "never":
        resume_from = None

    # --max-steps is an ABSOLUTE schedule position target: a resumed run
    # trains only the remaining steps and never overruns the config.
    resume_step = 0
    if resume_from is not None:
        _, _, peek = OQZHEVIModel.load_checkpoint(resume_from)
        resume_step = int(peek.get("metadata", {}).get("step", 0))
    config_max = int(train_cfg.schedule["max_steps"])
    target = args.max_steps if args.max_steps is not None else config_max
    per_run = target - resume_step
    if per_run <= 0:
        print(f"Already at step {resume_step} (>= target {target}): nothing "
              "to train. To extend, raise --max-steps or the config schedule.")
        return 0
    max_steps = per_run

    print(f" device/prec   : {device} / {precision}"
          + (" +GradScaler" if precision == "fp16" else ""))
    print(f" schedule      : {max_steps} steps this run "
          f"(target {target}, resumed from {resume_step}, config {config_max}), "
          f"warmup {warmup}, micro {micro} x accum {grad_accum}")
    print(f" checkpoints   : {out_dir} (every {save_every} steps, keep_last {keep_last})")
    print(f" resume        : {'AUTO -> ' + str(resume_from) if resume_from else ('auto (none found)' if args.resume == 'auto' else 'disabled')}")
    print(f" log           : {log_path}")
    if args.max_seconds:
        print(f" time guard    : stop safely after {args.max_seconds}s (checkpoint saved)")
    print("=" * 70)

    torch.manual_seed(train_cfg.seed)
    model = OQZHEVIModel(model_cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model         : {n_params:,} parameters "
          + ("(resumed)" if resume_from else "(random init)"))

    result = train_loop(
        model,
        train_cfg,
        tokens,
        device=device,
        max_steps=max_steps,
        micro_batch=micro,
        grad_accum=grad_accum,
        base_lr=base_lr,
        warmup_steps=warmup,
        seed=train_cfg.seed,
        log_path=log_path,
        save_every=save_every,
        eval_every=int(train_cfg.eval.get("every_steps", 500)),
        eval_tokens=eval_tokens,
        eval_batches=int(train_cfg.eval.get("eval_batches", 8)),
        resume_from=resume_from,
        data_label=data_label,
        precision=precision,
        max_seconds=args.max_seconds,
        ckpt_dir=out_dir,
        ckpt_keep_last=keep_last,
    )

    # ---- 6. honest summary -------------------------------------------
    reload_ok = False
    if result["ckpt_path"] and Path(result["ckpt_path"]).is_file():
        trained = result["model"]                      # lives on `device`
        loaded, _, payload = OQZHEVIModel.load_checkpoint(result["ckpt_path"])
        loaded = loaded.to(device)                     # match trained's device
        trained.eval(); loaded.eval()
        x = torch.randint(0, model_cfg.vocab_size, (1, 16), device=device)
        with torch.no_grad():
            a, _ = trained(x)
            b, _ = loaded(x)
        reload_ok = bool(torch.allclose(a, b, atol=1e-6))

    steps_done = result["steps"]
    print("-" * 70)
    print(f"steps this run : {steps_done} (stop_reason={result['stop_reason']})")
    print(f"first loss     : {result['first_loss']:.4f}")
    print(f"final loss     : {result['final_loss']:.4f}")
    if result["final_eval_loss"] is not None:
        print(f"eval loss      : {result['final_eval_loss']:.4f}")
    if result.get("amp_skips"):
        print(f"AMP skipped steps (fp16 inf/nan): {result['amp_skips']}")
    print(f"checkpoint     : {result['ckpt_path']} (reload verified: {reload_ok})")
    print(f"log            : {result['log_path']}")

    if not result["all_finite"]:
        print("FAILED: non-finite losses recorded.", file=sys.stderr)
        return 1
    if not reload_ok:
        print("FAILED: checkpoint reload mismatch.", file=sys.stderr)
        return 1

    # Step accounting across the WHOLE schedule (not just this run).
    final_payload = None
    try:
        _, _, final_payload = OQZHEVIModel.load_checkpoint(result["ckpt_path"])
        total_step = int(final_payload["metadata"].get("step", 0))
    except Exception:
        total_step = steps_done
    if total_step >= config_max:
        print(f"SCHEDULE COMPLETE: {total_step}/{config_max} steps — the full "
              "config training run finished. Any further claim needs "
              "evaluation (Phase 7).")
    elif total_step >= target:
        print(f"TARGET REACHED: {total_step}/{target} steps for this target, "
              f"but the config schedule is {config_max} steps — the model is "
              "PARTIALLY trained at best. Re-run --train to continue "
              "(auto-resume).")
    else:
        print(f"PARTIAL RUN: {total_step}/{target} steps completed so far — "
              "the model is PARTIALLY trained at best; re-run with --train to "
              "continue (auto-resume), or let a session time guard stop you "
              "safely and resume later.")
    print("Honesty: numbers above come from the JSONL log at "
          f"{result['log_path']} and the checkpoint on disk.")
    return 0


# ====================================================================== #
# CLI
# ====================================================================== #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-config", default="config/model_config.json")
    parser.add_argument("--config", "--training-config", dest="training_config",
                        default="config/training_config.json")
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate both config files and print a summary; does NOT train.",
    )
    # --- Phase 5 smoke options ----------------------------------------
    parser.add_argument("--smoke", action="store_true",
                        help="Run the Phase-5 CPU smoke test (few steps) instead of full training.")
    parser.add_argument("--fixture", action="store_true",
                        help="With --smoke: use SYNTHETIC tokens (CI), not the real corpus.")
    # --- Phase 6 full-training options --------------------------------
    parser.add_argument("--train", action="store_true",
                        help="FULL training run (Phase 6): hardware check, memory safe-stop, "
                             "AMP on CUDA, checkpoints + auto-resume, JSONL logs.")
    parser.add_argument("--allow-cpu", action="store_true",
                        help="Permit --train without a GPU (slow CPU fallback; fp32 only).")
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"],
                        help="Device override (default auto-detect).")
    parser.add_argument("--precision", default=None,
                        choices=["auto", "fp32", "fp16", "bf16"],
                        help="Precision preference (default: config precision.training).")
    parser.add_argument("--resume", default="auto",
                        help="'auto' (default: continue from checkpoint_latest.pt), "
                             "'never', or a checkpoint path.")
    parser.add_argument("--out-dir", default=None,
                        help="Checkpoint dir (default: config checkpoint.out_dir; "
                             "Colab: a Google Drive path; Kaggle: /kaggle/working/...).")
    parser.add_argument("--log", default=None, help="JSONL log path (default: config logging.log_path).")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Override schedule.max_steps (full schedule default).")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="Safe session guard: stop + checkpoint after N seconds.")
    parser.add_argument("--warmup", type=int, default=None, help="Override warmup steps.")
    parser.add_argument("--lr", type=float, default=None, help="Override base learning rate.")
    parser.add_argument("--micro-batch", type=int, default=None,
                        help="Override micro batch size (auto-lowered if memory estimate too high).")
    parser.add_argument("--grad-accum", type=int, default=None,
                        help="Override gradient accumulation steps.")
    parser.add_argument("--corpus", default="datasets/processed/train.txt")
    # smoke-only path defaults
    parser.add_argument("--ckpt", default="artifacts/smoke/smoke_checkpoint.pt")
    args = parser.parse_args(argv)

    # smoke defaults for lr/micro/log when not given
    if args.smoke:
        if args.lr is None:
            args.lr = 3e-3
        if args.micro_batch is None:
            args.micro_batch = 4
        if args.grad_accum is None:
            args.grad_accum = 1
        if args.log is None:
            args.log = "artifacts/smoke/train_log.jsonl"

    try:
        model_cfg, train_cfg = load_configs(args.model_config, args.training_config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2

    if args.check_config:
        est = model_cfg.estimate_num_params()
        print("Config check OK (nothing was trained).")
        print(f"  model_type      : {model_cfg.model_type} v{model_cfg.arch_version}")
        print(f"  vocab_size      : {model_cfg.vocab_size}")
        print(f"  block_size      : {model_cfg.block_size}")
        print(f"  layers/heads/d  : {model_cfg.n_layer} / {model_cfg.n_head} / {model_cfg.n_embd}")
        print(f"  est. parameters : ~{est['total_estimated']:,} (estimate; exact count in Phase 2)")
        print(f"  run_name/seed   : {train_cfg.run_name} / seed={train_cfg.seed}")
        print(f"  batch (micro x accum): {train_cfg.batch.get('micro_batch_size')} x "
              f"{train_cfg.batch.get('grad_accum_steps')}")
        print(f"  checkpoint dir  : {train_cfg.checkpoint.get('out_dir')}")
        print("Reminder: no model has been trained to completion; this only validates configs.")
        return 0

    if args.smoke and args.train:
        print("ERROR: choose one of --smoke or --train.", file=sys.stderr)
        return 2
    if args.smoke:
        return _run_smoke(args)
    if args.train:
        return _run_train(args)

    print(
        "STATUS: refusing to run without an explicit mode (accidental-run "
        "protection). Available modes:\n"
        "  --check-config   validate configuration files (trains nothing)\n"
        "  --smoke [--fixture]   Phase-5 CPU pipeline proof\n"
        "  --train [--allow-cpu] Phase-6 full training run\n"
        "No training was started and no GPU job was launched.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
