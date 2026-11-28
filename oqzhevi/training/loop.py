"""CPU-provable training loop — implemented in Phase 5.

Scope of Phase 5: the core loop (AdamW, warmup+cosine schedule, gradient
accumulation, JSONL logging, checkpoint save/resume) running on CPU with a
tiny step budget. Phase 6 adds GPU/hardware detection, mixed precision,
Colab Drive / Kaggle output checkpointing, and the full-size run.

Honesty rules:
- Every logged number comes from a real forward/backward pass.
- Fixture (synthetic) tokens are labeled SYNTHETIC everywhere; they only
  prove the pipeline works, never that a model was trained on real data.
- A run is only "successful" if losses were finite AND final <= first.
"""

from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from oqzhevi.model.config import ModelConfig, TrainingConfig
from oqzhevi.model.transformer import OQZHEVIModel
from oqzhevi.tokenizer import OqzheviTokenizer

__all__ = [
    "load_token_ids",
    "synthetic_token_ids",
    "lr_at",
    "sample_batch",
    "train_loop",
]


# --------------------------------------------------------------------- #
# Data helpers
# --------------------------------------------------------------------- #
def load_token_ids(text_path: Path, tokenizer: OqzheviTokenizer) -> torch.Tensor:
    """Tokenize a text file into a 1-D int64 tensor (real data)."""
    p = Path(text_path)
    if not p.is_file():
        raise FileNotFoundError(
            f"{p} not found — run scripts/prepare_dataset.py (or notebook 02) first"
        )
    text = p.read_text(encoding="utf-8")
    ids = tokenizer.encode(text)
    if len(ids) < 2:
        raise ValueError(f"token stream from {p} is too short ({len(ids)} ids)")
    return torch.tensor(ids, dtype=torch.long)


def synthetic_token_ids(
    vocab_size: int, n_tokens: int = 100_000, seed: int = 0, motif_len: int = 64
) -> torch.Tensor:
    """Deterministic, learnable patterned token stream for FIXTURE tests.

    Explicitly NOT real data — used to prove the training pipeline works
    on any machine (CI) without downloading corpora.
    """
    g = torch.Generator().manual_seed(seed)
    motif = torch.randint(0, vocab_size, (motif_len,), generator=g)
    reps = n_tokens // motif_len + 2
    return motif.repeat(reps)[:n_tokens]


# --------------------------------------------------------------------- #
# Schedule & batching
# --------------------------------------------------------------------- #
def lr_at(step: int, base_lr: float, warmup_steps: int,
          max_steps: int, min_lr_ratio: float = 0.1) -> float:
    """Linear warmup then cosine decay to base_lr * min_lr_ratio."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if max_steps <= warmup_steps:
        return base_lr
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    coeff = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * coeff


def sample_batch(
    tokens: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: str = "cpu",
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Random next-token pairs (x, y) with y = x shifted left by one."""
    n = tokens.numel()
    max_start = n - block_size - 1
    if max_start < 0:
        raise ValueError(
            f"token stream ({n} ids) shorter than block_size+1 ({block_size + 1})"
        )
    starts = torch.randint(0, max_start + 1, (batch_size,), generator=generator)
    x = torch.stack([tokens[s: s + block_size] for s in starts])
    y = torch.stack([tokens[s + 1: s + block_size + 1] for s in starts])
    return x.to(device), y.to(device)


# --------------------------------------------------------------------- #
# The loop
# --------------------------------------------------------------------- #
def train_loop(
    model: OQZHEVIModel,
    train_cfg: TrainingConfig,
    tokens: torch.Tensor,
    *,
    device: str = "cpu",
    max_steps: Optional[int] = None,
    micro_batch: Optional[int] = None,
    grad_accum: Optional[int] = None,
    base_lr: Optional[float] = None,
    warmup_steps: Optional[int] = None,
    seed: int = 42,
    log_path: Optional[Path] = None,
    ckpt_path: Optional[Path] = None,
    save_every: Optional[int] = None,
    eval_every: Optional[int] = None,
    eval_tokens: Optional[torch.Tensor] = None,
    eval_batches: int = 4,
    resume_from: Optional[Path] = None,
    data_label: str = "unspecified",
    precision: str = "fp32",
    max_seconds: Optional[float] = None,
    ckpt_dir: Optional[Path] = None,
    ckpt_keep_last: int = 3,
    announce=print,
) -> Dict[str, Any]:
    """Train `model` for `max_steps` optimizer steps on `tokens`.

    Returns a result dict whose fields are measured from this run only.
    Raises if any logged loss is non-finite (fp32) or if mixed precision
    is requested on CPU (never allowed).

    New in Phase 6: `precision` (fp32|fp16|bf16, CUDA only), `max_seconds`
    (safe session guard -> stop_reason "max_seconds"), `ckpt_dir`
    (checkpoint_latest.pt + checkpoint_step{N}.pt with keep-last pruning).
    """
    # --- resolve settings (explicit args override config) -------------
    sched = train_cfg.schedule
    batch_cfg = train_cfg.batch
    opt_cfg = train_cfg.optimizer
    ckpt_cfg = train_cfg.checkpoint
    eval_cfg = train_cfg.eval

    max_steps = int(max_steps if max_steps is not None else sched.get("max_steps", 1000))
    micro_batch = int(micro_batch if micro_batch is not None else batch_cfg.get("micro_batch_size", 8))
    grad_accum = int(grad_accum if grad_accum is not None else batch_cfg.get("grad_accum_steps", 1))
    base_lr = float(base_lr if base_lr is not None else opt_cfg.get("lr", 3e-4))
    warmup_steps = int(warmup_steps if warmup_steps is not None else sched.get("warmup_steps", 100))
    save_every = int(save_every if save_every is not None else ckpt_cfg.get("save_every_steps", 500))
    eval_every = int(eval_every if eval_every is not None else eval_cfg.get("every_steps", 500))
    min_lr_ratio = float(sched.get("min_lr_ratio", 0.1))
    block_size = model.config.block_size

    if max_steps <= 0 or micro_batch <= 0 or grad_accum <= 0:
        raise ValueError("max_steps, micro_batch, grad_accum must all be > 0")
    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError(f"unknown precision {precision!r}")
    if precision != "fp32" and str(device) == "cpu":
        raise ValueError(
            "mixed precision requires CUDA — CPU runs must use fp32 "
            "(config: precision.training is never forced on CPU)"
        )
    if ckpt_dir is not None and ckpt_path is not None:
        raise ValueError("pass either ckpt_dir or ckpt_path, not both")

    # --- resume (Phase 5 supports resuming the loop itself) -----------
    start_step = 0
    opt_state = None
    if resume_from is not None:
        resume_path = Path(resume_from)
        if not resume_path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {resume_path}")
        model, _, payload = OQZHEVIModel.load_checkpoint(resume_path)
        meta = payload.get("metadata", {})
        opt_state = meta.get("optimizer_state")
        start_step = int(meta.get("step", 0))
        announce(f"resumed from {resume_from} at step {start_step}")

    torch.manual_seed(seed)
    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(opt_cfg.get("weight_decay", 0.1)),
        betas=tuple(opt_cfg.get("betas", [0.9, 0.95])),
        eps=float(opt_cfg.get("eps", 1e-8)),
    )
    if opt_state is not None:
        optimizer.load_state_dict(opt_state)

    # Separate RNG for sampling so resume/eval never disturb reproducibility
    # of the main draw sequence more than necessary.
    gen = torch.Generator().manual_seed(seed + start_step)
    eval_gen = torch.Generator().manual_seed(seed + 10_000)

    # --- mixed precision (CUDA only; caller already refused CPU MP) ----
    use_autocast = precision in {"fp16", "bf16"}
    autocast_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    scaler = None
    if precision == "fp16":
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=True)
        except (AttributeError, TypeError):  # older torch
            scaler = torch.cuda.amp.GradScaler(enabled=True)
    amp_skips = 0
    stop_reason = "max_steps_reached"

    def _save(path: Path, step: int, train_loss: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save_checkpoint(
            path,
            step=step,
            optimizer_state=optimizer.state_dict(),
            train_loss=train_loss,
            data_label=data_label,
            precision=precision,
        )

    def _save_all(step: int, train_loss: float) -> None:
        if ckpt_dir is not None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            _save(ckpt_dir / "checkpoint_latest.pt", step, train_loss)
            step_file = ckpt_dir / f"checkpoint_step{step}.pt"
            _save(step_file, step, train_loss)
            # keep only the newest N step files (latest.pt always kept)
            step_files = sorted(
                ckpt_dir.glob("checkpoint_step*.pt"),
                key=lambda p: int(p.stem.replace("checkpoint_step", "")),
            )
            for old in step_files[:-max(1, ckpt_keep_last)]:
                old.unlink(missing_ok=True)
        elif ckpt_path is not None:
            _save(Path(ckpt_path), step, train_loss)

    log_f = None
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_f = log_path.open("a", encoding="utf-8")

    def _log(obj: Dict[str, Any]) -> None:
        if log_f is not None:
            log_f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            log_f.flush()

    n_params = sum(p.numel() for p in model.parameters())
    _log({
        "type": "run_start",
        "timestamp_unix": int(time.time()),
        "device": device,
        "data_label": data_label,
        "seed": seed,
        "max_steps": max_steps,
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "effective_batch": micro_batch * grad_accum,
        "block_size": block_size,
        "base_lr": base_lr,
        "warmup_steps": warmup_steps,
        "precision": precision,
        "max_seconds": max_seconds,
        "ckpt_dir": str(ckpt_dir) if ckpt_dir else None,
        "model_parameters": n_params,
        "tokens_available": int(tokens.numel()),
        "resumed_from": str(resume_from) if resume_from else None,
    })

    t0 = time.time()
    first_loss: Optional[float] = None
    last_loss: Optional[float] = None
    last_eval: Optional[float] = None
    losses: List[float] = []

    for step in range(start_step, start_step + max_steps):
        lr = lr_at(step, base_lr, warmup_steps, max_steps + start_step, min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=autocast_dtype)
            if use_autocast else nullcontext()
        )
        for _ in range(grad_accum):
            x, y = sample_batch(tokens, block_size, micro_batch, device, generator=gen)
            with amp_ctx:
                _, loss = model(x, y)
            if not torch.isfinite(loss):
                if precision == "fp32":
                    raise RuntimeError(f"non-finite loss at step {step}: {loss.item()}")
                # fp16: GradScaler skips the step; counted and reported honestly.
            scaled = (loss / grad_accum)
            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            accum_loss += float(loss.item() / grad_accum)
        if not math.isfinite(accum_loss) and precision == "fp32":
            raise RuntimeError(f"non-finite accumulated loss at step {step}")
        # fp16: a non-finite value may appear when the scaler skips a step;
        # it is logged as-is so all_finite honestly reflects reality.
        old_scale = scaler.get_scale() if scaler is not None else None
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < old_scale:
                amp_skips += 1  # scaler detected inf/nan and skipped this step
        else:
            optimizer.step()

        losses.append(accum_loss)
        if first_loss is None:
            first_loss = accum_loss
        last_loss = accum_loss

        record = {
            "step": step + 1,
            "train_loss": round(accum_loss, 6),
            "lr": lr,
            "elapsed_s": round(time.time() - t0, 3),
        }

        # --- evaluation (measured, only if eval data provided) --------
        if eval_tokens is not None and eval_every > 0 and (step + 1) % eval_every == 0:
            model.eval()
            eval_vals = []
            with torch.no_grad():
                for _ in range(eval_batches):
                    ex, ey = sample_batch(eval_tokens, block_size, micro_batch,
                                           device, generator=eval_gen)
                    _, eloss = model(ex, ey)
                    eval_vals.append(eloss.item())
            model.train()
            last_eval = sum(eval_vals) / len(eval_vals)
            record["eval_loss"] = round(last_eval, 6)

        _log(record)

        # --- checkpointing --------------------------------------------
        if save_every > 0 and (step + 1) % save_every == 0:
            _save_all(step + 1, accum_loss)
            record["checkpoint"] = str(ckpt_dir or ckpt_path)
            announce(f"step {step + 1}: loss {accum_loss:.4f} "
                     + (f"eval {last_eval:.4f} " if last_eval is not None else "")
                     + f"-> checkpoint saved")

        # --- session guard (Colab/Kaggle disconnects, quotas) ----------
        if max_seconds is not None and (time.time() - t0) >= max_seconds:
            stop_reason = "max_seconds"
            announce(f"stopping safely at step {step + 1}: "
                     f"time budget {max_seconds}s reached (checkpoint will be saved)")
            break

    # final checkpoint (always: latest.pt when ckpt_dir given, else ckpt_path)
    if ckpt_dir is not None or ckpt_path is not None:
        if stop_reason == "max_steps_reached":
            final_step = start_step + max_steps
        else:  # stopped early by max_seconds guard
            final_step = step + 1
        _save_all(final_step, last_loss if last_loss is not None else float("nan"))

    if log_f is not None:
        _log({
            "type": "run_end",
            "steps_done": max_steps,
            "first_loss": first_loss,
            "final_loss": last_loss,
            "final_eval_loss": last_eval,
            "final_lr": lr_at(step, base_lr, warmup_steps,
                              max_steps + start_step, min_lr_ratio),
            "elapsed_s": round(time.time() - t0, 3),
            "stop_reason": stop_reason,
            "amp_skips": amp_skips,
            "checkpoint": str(ckpt_dir or ckpt_path) if (ckpt_dir or ckpt_path) else None,
        })
        log_f.close()

    assert first_loss is not None and last_loss is not None
    return {
        "steps": step + 1,  # actual optimizer steps in THIS run (early-stop safe)
        # NOTE: on resume this is the RELOADED model, not the object passed
        # in — callers must use this reference for any post-run comparison.
        "model": model,
        "first_loss": first_loss,
        "final_loss": last_loss,
        "final_eval_loss": last_eval,
        "decreased": bool(last_loss <= first_loss),
        "all_finite": bool(all(math.isfinite(v) for v in losses)),
        "elapsed_s": round(time.time() - t0, 3),
        "log_path": str(log_path) if log_path else None,
        "ckpt_path": str(ckpt_dir / "checkpoint_latest.pt") if ckpt_dir else (
            str(ckpt_path) if ckpt_path else None),
        "stop_reason": stop_reason,
        "amp_skips": amp_skips,
        "precision": precision,
        "data_label": data_label,
        "resumed_from": str(resume_from) if resume_from else None,
    }
