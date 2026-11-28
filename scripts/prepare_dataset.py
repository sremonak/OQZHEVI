#!/usr/bin/env python3
"""Prepare the OQZHEVI training dataset — IMPLEMENTED IN PHASE 3.

Phase 1 status: entry point exists; the pipeline itself is not written yet.
Running it now prints an honest status and exits non-zero so no one can
mistake it for a completed step.

Planned usage (Phase 3):
    python scripts/prepare_dataset.py --config config/training_config.json
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/training_config.json")
    args = parser.parse_args(argv)
    print(
        "STATUS: dataset preparation is not implemented yet (Phase 3).\n"
        "No dataset has been downloaded, cleaned, or split by this script.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
