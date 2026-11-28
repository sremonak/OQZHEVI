#!/usr/bin/env python3
"""Evaluate an OQZHEVI checkpoint (Phase 7).

Measures THIS checkpoint on a held-out split of the project's own
corpus: loss/perplexity (overall + per-language), seeded bilingual
generation samples with repetition indicators, and learning curves
from the training log. Writes a JSON report and prints a summary.

Honesty rules:
  - refuses (exit 1) when no checkpoint exists — never invents numbers;
  - refuses (exit 2) when the corpus/tokenizer is missing;
  - labels model_status (random / partial / completed schedule);
  - these are NOT benchmark scores — no external model is compared.

Usage:
    python scripts/evaluate.py                       # auto-find checkpoint
    python scripts/evaluate.py --checkpoint path.pt --split test
    python scripts/evaluate.py --report out.json --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oqzhevi.model.config import load_configs  # noqa: E402

DEFAULT_CKPT = Path("artifacts/checkpoints/checkpoint_latest.pt")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default=str(DEFAULT_CKPT),
                        help="checkpoint .pt (default: artifacts/checkpoints/"
                             "checkpoint_latest.pt)")
    parser.add_argument("--split", default="test",
                        choices=["train", "validation", "test"])
    parser.add_argument("--data-dir", default="datasets/processed",
                        help="directory holding train/val/test.txt")
    parser.add_argument("--model-config", default="config/model_config.json")
    parser.add_argument("--training-config", "--config",
                        dest="training_config",
                        default="config/training_config.json")
    parser.add_argument("--report", default=None,
                        help="output JSON (default: config eval.report_path)")
    parser.add_argument("--log", default=None,
                        help="training JSONL for curves (default: config "
                             "logging.log_path)")
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args(argv)

    from oqzhevi.evaluation import (
        evaluate_split,
        extract_curves,
        generate_samples,
        model_status,
    )
    from oqzhevi.model.transformer import OQZHEVIModel
    from oqzhevi.tokenizer import OqzheviTokenizer

    # ---- 1. checkpoint (refuse honestly if absent) --------------------
    ckpt = Path(args.checkpoint)
    if not ckpt.is_file():
        print(
            f"CHECKPOINT NOT FOUND: {ckpt}\n"
            "Nothing to evaluate — no evaluation numbers have been "
            "produced. Train first (scripts/train.py --train, or notebook "
            "04 on Colab), then re-run this script.",
            file=sys.stderr,
        )
        return 1

    # ---- 2. configs + corpus (refuse honestly if absent) --------------
    try:
        model_cfg, train_cfg = load_configs(args.model_config,
                                            args.training_config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2

    split_files = {"train": "train.txt", "validation": "val.txt",
                   "test": "test.txt"}
    split_path = Path(args.data_dir) / split_files[args.split]
    if not split_path.is_file():
        print(
            f"CORPUS NOT FOUND: {split_path}\n"
            "Run `python scripts/prepare_dataset.py` first (or notebook "
            "02). No evaluation numbers have been produced.",
            file=sys.stderr,
        )
        return 2
    tok_path = Path(train_cfg.tokenizer["path"])
    if not tok_path.is_file():
        print(f"TOKENIZER NOT FOUND: {tok_path}", file=sys.stderr)
        return 2

    # ---- 3. device -----------------------------------------------------
    import torch

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
        if device == "cuda" and not torch.cuda.is_available():
            print("CUDA requested but not available.", file=sys.stderr)
            return 2

    # ---- 4. load (project checkpoint only) -----------------------------
    model, cfg2, payload = OQZHEVIModel.load_checkpoint(ckpt,
                                                        map_location="cpu")
    meta = payload.get("metadata", {})
    step = int(meta.get("step", 0))
    data_label = str(meta.get("data_label", "unspecified"))
    status = model_status(data_label, step,
                          int(train_cfg.schedule["max_steps"]))
    model = model.to(device)
    model.eval()
    tokenizer = OqzheviTokenizer.from_file(tok_path)

    print("=" * 70)
    print("OQZHEVI EVALUATION (Phase 7)")
    print(f" checkpoint : {ckpt}")
    print(f"   step={step} | precision={meta.get('precision')} | "
          f"data_label={data_label}")
    print(f"   model_status: {status}")
    print(f" split      : {args.split} ({split_path})")
    print(f" device     : {device}")
    print(" NOTE       : metrics of THIS checkpoint on OUR corpus — "
          "not a benchmark; no external baseline.")
    print("=" * 70)

    # ---- 5. metrics ----------------------------------------------------
    # evaluate the model AS IT IS: block_size comes from the checkpoint's
    # own config, not from the repo config file
    manifest_docs = None
    try:
        manifest = json.loads(
            Path(train_cfg.dataset["manifest"]).read_text(encoding="utf-8"))
        manifest_docs = manifest["splits"]["documents"].get(args.split)
    except (OSError, KeyError, ValueError):
        manifest_docs = None
    split_res = evaluate_split(model, split_path, tokenizer,
                               cfg2.block_size, device,
                               documents_in_manifest=manifest_docs)
    ov = split_res["overall"]
    print(f" loss       : {ov['loss']}  |  perplexity: {ov['perplexity']}")
    print(f" tokens     : {ov['tokens_scored']} scored in {ov['blocks']} "
          "contiguous blocks (deterministic)")
    for lang, r in split_res["by_language"].items():
        print(f"   [{lang}] loss {r['loss']} | ppl {r['perplexity']} | "
              f"{r['segments']} segments, {r['tokens_scored']} tokens")

    samples = generate_samples(
        model, tokenizer, seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature, top_k=args.top_k, device=device,
    )
    print(f" generation : {len(samples)} seeded samples (seed={args.seed})")
    for s in samples:
        rep = s["repetition"]
        flag = " ⚠️ repetition" if rep.get("possible_collapse") else ""
        one = " ".join(s["text"].split())[:110]
        print(f"   · {s['prompt']!r} -> {one!r}{flag}")

    log_path = Path(args.log or train_cfg.logging["log_path"])
    curves = extract_curves(log_path)
    if curves.get("available"):
        print(f" curves     : {len(curves['train'])} train points, "
              f"{len(curves['eval'])} eval points from {log_path}")
    else:
        print(f" curves     : unavailable ({curves.get('reason')})")

    # ---- 6. report ------------------------------------------------------
    report = {
        "schema": "oqzhevi_eval_report/v1",
        "generated_utc": __import__("time").strftime(
            "%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()),
        "checkpoint": {
            "path": str(ckpt),
            "step": step,
            "data_label": data_label,
            "train_loss_at_save": meta.get("train_loss"),
            "precision": meta.get("precision"),
            "model_parameters": sum(p.numel() for p in model.parameters()),
        },
        "model_status": status,
        "split": args.split,
        "metrics": split_res,
        "generation": {
            "seed": args.seed,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "max_new_tokens": args.max_new_tokens,
            "samples": samples,
        },
        "curves": curves,
        "environment": {
            "torch": torch.__version__,
            "device": device,
            "python": sys.version.split()[0],
        },
        "honesty": (
            "Evaluation metrics of THIS checkpoint on this project's own "
            "held-out corpus. Not a benchmark: no external model or "
            "leaderboard is involved, and model_status must be quoted "
            "alongside any number."
        ),
    }

    report_path = Path(args.report or (
        Path(train_cfg.eval.get("report_path",
                                "artifacts/eval_reports"))
        / "eval_report.json"))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(f" report     : {report_path}")
    print(f" DONE — model_status={status}, split loss={ov['loss']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
