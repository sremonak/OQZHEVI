#!/usr/bin/env python3
"""OQZHEVI training entry point — REAL TRAINING ARRIVES IN PHASE 6.

Phase 1 provides `--check-config`, which loads and cross-validates
config/model_config.json and config/training_config.json WITHOUT training
anything. The actual training loop (CPU smoke test in Phase 5, GPU runs in
Phase 6) is intentionally not implemented yet — this script never claims
progress it cannot prove from logs.

Usage:
    python scripts/train.py --check-config
    python scripts/train.py --config config/training_config.json   # Phase 6
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python scripts/train.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oqzhevi.model.config import load_configs  # noqa: E402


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

    print(
        "STATUS: the training loop is not implemented yet (Phases 5-6).\n"
        "No training was started, no GPU job was launched. "
        "Use --check-config to validate configuration files.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
