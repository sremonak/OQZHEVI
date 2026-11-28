"""Training package for OQZHEVI — Phase 5 delivers the CPU smoke loop.

`loop.train_loop` is the shared core: AdamW, warmup+cosine, gradient
accumulation, JSONL logging, checkpoint save/resume. Phase 6 layers
GPU detection, mixed precision, and Drive/Kaggle artifact paths on top.
"""

from oqzhevi.training.loop import (
    load_token_ids,
    lr_at,
    sample_batch,
    synthetic_token_ids,
    train_loop,
)

__all__ = [
    "load_token_ids",
    "lr_at",
    "sample_batch",
    "synthetic_token_ids",
    "train_loop",
]
