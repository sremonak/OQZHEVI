#!/usr/bin/env python3
"""Generate text / chat with a trained OQZHEVI checkpoint (Phase 8).

Honesty rules (never violated):
  - no checkpoint -> "MODEL NOT TRAINED YET", exit 1; NO third-party
    model is ever used as a fallback;
  - every run prints the checkpoint's metadata header (step, data_label,
    model_status) BEFORE any generated text;
  - output is labelled experimental (own-corpus model, not a benchmark,
    not a commercial assistant).

Usage:
    python scripts/generate.py --prompt "…" [--checkpoint DIR|FILE]
    python scripts/generate.py --interactive [--template qa]
    python scripts/generate.py --status           # availability probe only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_CHECKPOINT = Path("artifacts/checkpoints")


def _print_header(engine) -> None:
    h = engine.header
    print("=" * 70)
    print("OQZHEVI INFERENCE (Phase 8)")
    print(f" checkpoint   : {h['checkpoint']}")
    print(f" step         : {h['step']} | data_label: {h['data_label']}")
    print(f" model_status : {h['model_status']}")
    print(f" parameters   : {h['model_parameters']:,} | "
          f"block_size {h['block_size']} | device {h['device']}")
    print(f" NOTE         : {h['honesty']}")
    print("=" * 70)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompt", default="",
                        help="one-shot completion prompt")
    parser.add_argument("--interactive", action="store_true",
                        help="CLI chat loop (commands: quit / exit)")
    parser.add_argument("--status", action="store_true",
                        help="only report checkpoint availability/status")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT),
                        help="checkpoint .pt file OR a directory containing "
                             "checkpoint_latest.pt")
    parser.add_argument("--tokenizer", default="config/tokenizer.json")
    parser.add_argument("--template", default="none",
                        choices=["none", "qa"],
                        help="prompt framing: none=raw continuation, "
                             "qa=User/Assistant framing")
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    from oqzhevi.inference import (
        complete,
        inference_status,
        load_for_inference,
        resolve_checkpoint,
    )

    # ---- availability probe (works without loading weights) ------------
    st = inference_status(args.checkpoint)
    if args.status:
        for k, v in st.items():
            print(f"{k}: {v}")
        return 0 if st["available"] else 1

    # ---- no checkpoint -> honest refusal (never a third-party fallback)
    ckpt = resolve_checkpoint(args.checkpoint)
    if not st["available"]:
        print(
            "MODEL NOT TRAINED YET: no usable checkpoint at "
            f"'{ckpt}'.\n"
            f"reason: {st['reason']}\n"
            "No third-party model will be used as a fallback. Train first "
            "(scripts/train.py --train, or notebook 04 on Colab).",
            file=sys.stderr,
        )
        return 1

    # ---- load -----------------------------------------------------------
    try:
        engine = load_for_inference(
            ckpt, device=args.device, tokenizer_path=args.tokenizer,
            prompt_style=args.template,
        )
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.device == "cuda" and engine.device != "cuda":
        print("NOTE: CUDA requested but unavailable — running on CPU.",
              file=sys.stderr)

    _print_header(engine)

    # ---- interactive CLI chat ------------------------------------------
    if args.interactive:
        print("interactive chat — type 'quit' or 'exit' to stop "
              f"(seed starts at {args.seed}, advances each turn)")
        turn = 0
        while True:
            try:
                user = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user:
                continue
            if user.lower() in {"quit", "exit"}:
                break
            res = complete(engine, user,
                           max_new_tokens=args.max_new_tokens,
                           temperature=args.temperature,
                           top_k=args.top_k,
                           seed=args.seed + turn)
            turn += 1
            one = " ".join(res["text"].split())
            print(f"oqzhevi> {one}")
        print(f"[chat ended after {turn} turn(s)]")
        return 0

    # ---- one-shot completion -------------------------------------------
    if not args.prompt.strip():
        print("ERROR: provide --prompt, --interactive, or --status.",
              file=sys.stderr)
        return 2
    res = complete(engine, args.prompt,
                   max_new_tokens=args.max_new_tokens,
                   temperature=args.temperature,
                   top_k=args.top_k,
                   seed=args.seed)
    print("generated:")
    print(res["text"].strip())
    print("-" * 70)
    print(f"[model_status={res['model_status']} | step={res['step']} | "
          f"seed={res['seed']} | new_tokens={res['new_tokens']} | "
          "experimental output — not a benchmark]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
