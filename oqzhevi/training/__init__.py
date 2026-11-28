"""Training package for OQZHEVI — Phase 5 loop + Phase 6 hardware safety.

`loop.train_loop` is the shared core: AdamW, warmup+cosine, gradient
accumulation, JSONL logging, checkpoint save/resume (Phase 6 adds
fp16/bf16-on-CUDA, a session time guard, and latest+step checkpoint
rotation). `hardware` measures the device, ESTIMATES training memory
against real capacity, and refuses runs that do not fit.
"""

from oqzhevi.training.hardware import (
    detect_hardware,
    estimate_training_memory,
    memory_verdict,
    resolve_device_precision,
)
from oqzhevi.training.loop import (
    load_token_ids,
    lr_at,
    sample_batch,
    synthetic_token_ids,
    train_loop,
)

__all__ = [
    "detect_hardware",
    "estimate_training_memory",
    "load_token_ids",
    "lr_at",
    "memory_verdict",
    "resolve_device_precision",
    "sample_batch",
    "synthetic_token_ids",
    "train_loop",
]
