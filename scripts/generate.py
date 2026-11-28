#!/usr/bin/env python3
"""Generate text with OQZHEVI — INFERENCE ARRIVES IN PHASE 8.

Honesty rule: if no trained checkpoint exists (the case right now), this
script reports "model not trained yet" and exits non-zero. It never falls
back to a third-party pretrained model.

Planned usage (Phase 8):
    python scripts/generate.py --prompt "..." --max-new-tokens 50 \
        --temperature 0.8 --top-k 40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_CHECKPOINT = Path("artifacts/checkpoints")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompt", default="")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args(argv)

    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        print(
            "MODEL NOT TRAINED YET: no checkpoint found at "
            f"'{ckpt}'.\n"
            "OQZHEVI has no trained (or even randomly initialized) weights on disk. "
            "Text generation is impossible until real training completes in Phase 6-7. "
            "No third-party model will be used as a fallback.",
            file=sys.stderr,
        )
        return 1

    print(
        "STATUS: a checkpoint file exists, but the inference loader is not "
        "implemented yet (Phase 8).",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
