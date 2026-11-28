"""Training loop for OQZHEVI — IMPLEMENTED IN PHASES 5–6.

Will contain:
    - CPU smoke test (few steps, tiny batch, asserts finite loss)
    - GPU training loop with gradient accumulation, optional mixed precision
    - hardware detection & memory estimation before every run
    - frequent checkpointing + resume from latest valid checkpoint
    - JSONL training logs (the only acceptable proof of real training)
Safety rules: stop cleanly on OOM; never request paid resources; never
loop forever waiting for a free GPU.
"""

from __future__ import annotations

__all__: list[str] = []
