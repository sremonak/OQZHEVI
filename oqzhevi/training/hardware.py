"""Hardware detection & memory estimation — implemented in Phase 6.

Everything here is MEASURED (RAM, VRAM, device names) or clearly labeled
ESTIMATED (memory model). Rules enforced by callers:

- Mixed precision only on CUDA (never on CPU).
- If estimated memory does not fit the device, training stops safely —
  micro-batch is lowered automatically where possible, otherwise the run
  refuses to start. No paid runtime, no endless GPU-wait loops.
"""

from __future__ import annotations

import math
import platform
import shutil
from typing import Any, Dict, Optional, Tuple

from oqzhevi.model.config import ModelConfig

__all__ = [
    "detect_hardware",
    "estimate_training_memory",
    "resolve_device_precision",
    "memory_verdict",
]


def detect_hardware() -> Dict[str, Any]:
    """Measure the current machine (CPU/RAM/GPU/VRAM/disk). No probing loops."""
    import multiprocessing
    import os
    import sys

    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": multiprocessing.cpu_count(),
        "ram_gb": None,
        "cuda_available": False,
        "cuda_device_count": 0,
        "gpu_name": None,
        "vram_gb": None,
        "bf16_supported": False,
        "disk_free_gb": None,
    }
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    info["ram_gb"] = round(int(line.split()[1]) / 1024**2, 1)
                    break
    except OSError:
        pass
    if info["ram_gb"] is None:
        try:
            import psutil
            info["ram_gb"] = round(psutil.virtual_memory().total / 1024**3, 1)
        except Exception:
            pass
    try:
        import torch
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["cuda_device_count"] = torch.cuda.device_count()
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["vram_gb"] = round(props.total_memory / 1024**3, 2)
            info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    except Exception:
        pass
    try:
        info["disk_free_gb"] = round(shutil.disk_usage(os.getcwd()).free / 1024**3, 1)
    except OSError:
        pass
    return info


def estimate_training_memory(
    model_cfg: ModelConfig,
    micro_batch: int,
    precision: str = "fp32",
    grad_accum: int = 1,
) -> Dict[str, Any]:
    """ESTIMATED training memory footprint (bytes) — labeled, never measured.

    Model (rough but conservative):
      - optimizer/model/grads: 16 bytes per parameter (fp32 weights +
        grads + AdamW moments; with autocast the master stays fp32)
      - activations: micro_batch * block_size * n_layer * n_embd * 12
        (a standard ~12 working tensors per layer heuristic) * dtype size
      - logits + their gradient: micro_batch * block_size * vocab *
        (logit dtype + 4 for fp32 grad)
      - headroom: +20%
    grad_accum does not multiply steady-state memory (micro-batches are
    freed between accumulation steps) — reported for completeness only.
    """
    d = model_cfg.n_embd
    T = model_cfg.block_size
    L = model_cfg.n_layer
    V = model_cfg.vocab_size

    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError(f"unknown precision {precision!r}")
    act_dtype = 4 if precision == "fp32" else 2
    logit_dtype = 4 if precision == "fp32" else 2  # logits often kept fp32 under autocast

    params = sum(1 for _ in ()) or (  # noqa: cheap: use config math instead of model
        (V * d) + (T * d) + L * (12 * d * d + 2 * d) + (2 * d)
    )
    optimizer_bytes = params * 16
    activations = micro_batch * T * L * d * 12 * act_dtype
    logits = micro_batch * T * V * (logit_dtype + 4)
    subtotal = optimizer_bytes + activations + logits
    total = int(subtotal * 1.2)
    return {
        "estimated": True,  # never a measurement
        "parameters": params,
        "optimizer_weights_grad_bytes": optimizer_bytes,
        "activations_bytes": activations,
        "logits_grad_bytes": logits,
        "total_bytes": total,
        "total_gb": round(total / 1024**3, 3),
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "precision": precision,
    }


def resolve_device_precision(
    preference: str = "auto", hw: Optional[Dict[str, Any]] = None
) -> Tuple[str, str, bool]:
    """Pick (device, precision, use_scaler) honestly.

    preference: config precision.training value ("auto" | "fp32" | "fp16" | "bf16").
    - CUDA + auto  -> bf16 if supported, else fp16 (+GradScaler)
    - no CUDA      -> (cpu, fp32) ALWAYS; mixed precision on CPU is refused.
    """
    hw = hw if hw is not None else detect_hardware()
    pref = (preference or "auto").lower()
    if pref in {"off", "no", "none"}:
        pref = "fp32"

    if not hw.get("cuda_available"):
        return "cpu", "fp32", False

    if pref == "fp32":
        return "cuda", "fp32", False
    if pref == "bf16":
        if hw.get("bf16_supported"):
            return "cuda", "bf16", False
        pref = "fp16"  # fall back through fp16
    if pref == "fp16":
        return "cuda", "fp16", True
    # auto
    if hw.get("bf16_supported"):
        return "cuda", "bf16", False
    return "cuda", "fp16", True


def memory_verdict(
    estimated_bytes: int, hw: Dict[str, Any], device: str
) -> Dict[str, Any]:
    """Compare an ESTIMATE against measured capacity -> safe-to-run verdict."""
    if device.startswith("cuda"):
        capacity = hw.get("vram_gb")
        capacity_name = "vram"
    else:
        capacity = hw.get("ram_gb")
        capacity_name = "ram"
    if capacity is None:
        return {"status": "unknown", "capacity_gb": None,
                "reason": f"could not measure {capacity_name}"}
    capacity_bytes = int(capacity * 1024**3)
    # 5% reserve for CUDA context / runtime overhead
    usable = capacity_bytes * 0.95 if device.startswith("cuda") else capacity_bytes * 0.90
    need = estimated_bytes
    ratio = need / max(1, usable)
    if ratio <= 1.0:
        status = "ok" if ratio < 0.75 else "marginal"
    else:
        status = "insufficient"
    return {
        "status": status,
        "capacity_name": capacity_name,
        "capacity_gb": capacity,
        "usable_gb": round(usable / 1024**3, 3),
        "estimated_need_gb": round(need / 1024**3, 3),
        "ratio": round(ratio, 3),
        "reason": (
            "estimate fits with headroom" if status == "ok"
            else "estimate is close to capacity; lower micro_batch if it crashes"
            if status == "marginal"
            else f"estimated {round(need/1024**3,2)} GB exceeds usable "
                 f"{round(usable/1024**3,2)} GB — refusing to start"
        ),
    }
