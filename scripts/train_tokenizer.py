#!/usr/bin/env python3
"""Train the OQZHEVI tokenizer on the project's own corpus — PHASE 3.

Phase 1 status: entry point exists; tokenizer training is not written yet.
Running it now prints an honest status and exits non-zero.

Planned usage (Phase 3):
    python scripts/train_tokenizer.py --corpus datasets/processed/train.txt \
        --vocab-size 8192 --out artifacts/tokenizer.json
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default=None)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--out", default="artifacts/tokenizer.json")
    args = parser.parse_args(argv)
    print(
        "STATUS: tokenizer training is not implemented yet (Phase 3).\n"
        "No tokenizer has been trained; artifacts/tokenizer.json does not exist.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
