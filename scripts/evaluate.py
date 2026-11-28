#!/usr/bin/env python3
"""Evaluate an OQZHEVI checkpoint — IMPLEMENTED IN PHASE 7.

Phase 1 status: entry point exists only. There are no checkpoints to
evaluate, so this script always exits non-zero with an honest message.

Planned usage (Phase 7):
    python scripts/evaluate.py --checkpoint artifacts/checkpoints/latest.pt
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    args = parser.parse_args(argv)
    print(
        "STATUS: evaluation is not implemented yet (Phase 7), and no trained "
        "checkpoint exists to evaluate. No benchmark numbers have been produced.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
