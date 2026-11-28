#!/usr/bin/env python3
"""OQZHEVI training entry point.

Modes:
  --check-config   validate config files, train nothing, exit 0.
  --smoke          PHASE 5: CPU-only smoke test — a few real optimizer
                   steps on a tiny batch proving the pipeline works
                   (finite, decreasing loss + JSONL log + checkpoint
                   save/reload). Default data = the prepared corpus;
                   --fixture uses clearly-labeled SYNTHETIC tokens so the
                   test runs anywhere (CI) without data downloads.
  (default)        refuse honestly: the FULL training run is Phase 6.

Usage:
    python scripts/train.py --check-config
    python scripts/train.py --smoke                     # real corpus, CPU
    python scripts/train.py --smoke --fixture           # synthetic, CPU, CI
    python scripts/train.py                             # Phase 6 (not yet)
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

# Allow running as `python scripts/train.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oqzhevi.model.config import load_configs  # noqa: E402


def _run_smoke(args: argparse.Namespace) -> int:
    import torch

    from oqzhevi.tokenizer import OqzheviTokenizer
    from oqzhevi.training import (
        load_token_ids,
        synthetic_token_ids,
        train_loop,
    )
    from oqzhevi.model.transformer import OQZHEVIModel

    model_cfg, train_cfg = load_configs(args.model_config, args.training_config)

    # ------------------------------------------------------------------ #
    # Data selection — explicitly labeled, never ambiguous
    # ------------------------------------------------------------------ #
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

    # ------------------------------------------------------------------ #
    # CPU smoke settings (override full-run settings; printed honestly)
    # ------------------------------------------------------------------ #
    max_steps = args.max_steps or int(train_cfg.hardware.get("cpu_smoke_test_steps", 20))
    micro_batch = args.micro_batch          # small: fits anywhere
    grad_accum = args.grad_accum
    warmup = min(5, max(0, max_steps // 4))  # short warmup so 20 steps show movement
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
        resume_from=Path(args.resume) if args.resume else None,
        data_label=data_label,
    )

    # ------------------------------------------------------------------ #
    # Verify checkpoint reload behaves identically
    # ------------------------------------------------------------------ #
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

    # ------------------------------------------------------------------ #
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
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Smoke steps (default: hardware.cpu_smoke_test_steps).")
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--corpus", default="datasets/processed/train.txt")
    parser.add_argument("--log", default="artifacts/smoke/train_log.jsonl")
    parser.add_argument("--ckpt", default="artifacts/smoke/smoke_checkpoint.pt")
    parser.add_argument("--resume", default=None,
                        help="Resume smoke run from a checkpoint (Phase 5 resume support).")
    args = parser.parse_args(argv)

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
        print("Reminder: no model has been trained yet; this only validates configs.")
        return 0

    if args.smoke:
        return _run_smoke(args)

    print(
        "STATUS: full training is not implemented yet (Phase 6). "
        "No training was started, no GPU job was launched. "
        "Available now: --check-config (validate configs) and "
        "--smoke [--fixture] (Phase-5 CPU pipeline proof).",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
