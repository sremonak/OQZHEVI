"""Evaluation metrics — implemented in Phase 7.

All numbers produced here are measurements OF ONE CHECKPOINT on a
held-out split of this project's own corpus. They are NOT a benchmark:
no external model is compared, no leaderboard claim is made. Every
report carries `model_status` so a random, partial, or full run can
never be conflated.

Determinism: loss computation is fully deterministic (eval mode, no
dropout, contiguous non-overlapping blocks). Generation is seeded via
`torch.manual_seed` so the same seed reproduces the same sample text.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from oqzhevi.data.pipeline import classify_language

__all__ = [
    "compute_loss",
    "evaluate_split",
    "repetition_stats",
    "generate_samples",
    "extract_curves",
    "model_status",
    "perplexity",
    "DEFAULT_PROMPTS",
]

DEFAULT_PROMPTS = [
    "বাংলাদেশের ইতিহাস",
    "সেই গল্পের শুরু হয়",
    "The history of computing",
    "In a distant land there lived",
]

_BATCH = 16


def perplexity(loss: float) -> Optional[float]:
    """exp(loss), or None when it would overflow JSON/float sanity."""
    if not math.isfinite(loss):
        return None
    if loss > 700:  # exp(700) ~ 1e304 — beyond practical display
        return None
    return math.exp(loss)


def _blocks(tokens: torch.Tensor, block_size: int):
    """Contiguous, non-overlapping (x, y) chunks: every token scored once
    (except the very first token of the stream)."""
    need = block_size + 1
    n = (tokens.numel() - 1) // block_size
    for i in range(n):
        chunk = tokens[i * block_size: i * block_size + need]
        yield chunk[:-1], chunk[1:]


@torch.no_grad()
def compute_loss(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    block_size: int,
    device: str = "cpu",
    max_blocks: Optional[int] = None,
) -> Dict[str, Any]:
    """Deterministic mean NLL (nats) over contiguous blocks.

    Returns loss / perplexity / token & block counts. Weighted correctly:
    each block contributes its mean scaled by its position count.
    """
    model.eval()
    total_nll = 0.0
    total_positions = 0
    blocks_done = 0
    xs: List[torch.Tensor] = []
    ys: List[torch.Tensor] = []

    def flush() -> None:
        nonlocal total_nll, total_positions, blocks_done, xs, ys
        if not xs:
            return
        x = torch.stack(xs).to(device)
        y = torch.stack(ys).to(device)
        _, loss = model(x, y)  # mean over the batch's positions
        n_pos = y.numel()
        total_nll += float(loss.item()) * n_pos
        total_positions += n_pos
        blocks_done += len(xs)
        xs, ys = [], []

    for x, y in _blocks(tokens, block_size):
        xs.append(x)
        ys.append(y)
        if len(xs) >= _BATCH:
            flush()
        if max_blocks is not None and blocks_done >= max_blocks:
            break
    flush()

    if total_positions == 0:
        raise ValueError(
            f"token stream too short for block_size={block_size} "
            f"({tokens.numel()} tokens)"
        )
    loss = total_nll / total_positions
    return {
        "loss": round(loss, 6),
        "perplexity": perplexity(loss),
        "tokens_scored": total_positions,
        "blocks": blocks_done,
        "deterministic": True,
    }


def _read_segments(split_path: Path) -> List[str]:
    """Blank-line-separated paragraph segments of a split file.

    NOTE: a single document may contain internal blank lines, so segments
    are NOT documents — true per-split document counts come from the
    manifest (`documents_in_manifest`) and are reported separately.
    """
    text = Path(split_path).read_text(encoding="utf-8")
    segs = [d for d in text.split("\n\n") if d.strip()]
    if not segs:
        raise ValueError(f"no text parsed from {split_path}")
    return segs


@torch.no_grad()
def evaluate_split(
    model: torch.nn.Module,
    split_path: Path,
    tokenizer,
    block_size: int,
    device: str = "cpu",
    documents_in_manifest: Optional[int] = None,
) -> Dict[str, Any]:
    """Overall + per-language loss on one split file.

    Language is re-classified per segment with the same
    `classify_language` rule used by the data pipeline (bn/en/mixed/other);
    each language's segments are concatenated into ONE stream so every
    token of that language is scored (no short-segment drops).
    """
    segments = _read_segments(split_path)
    overall_tokens = torch.tensor(
        tokenizer.encode(Path(split_path).read_text(encoding="utf-8")),
        dtype=torch.long,
    )
    overall = compute_loss(model, overall_tokens, block_size, device)

    streams: Dict[str, List[int]] = {}
    seg_counts: Dict[str, int] = {}
    for seg in segments:
        lang = classify_language(seg)
        seg_counts[lang] = seg_counts.get(lang, 0) + 1
        streams.setdefault(lang, []).extend(tokenizer.encode(seg))

    by_language: Dict[str, Any] = {}
    skipped: Dict[str, str] = {}
    for lang, ids in sorted(streams.items()):
        if len(ids) < block_size + 1:
            skipped[lang] = (f"stream too short for one block "
                             f"({len(ids)} < {block_size + 1} tokens)")
            continue
        res = compute_loss(model, torch.tensor(ids, dtype=torch.long),
                           block_size, device)
        by_language[lang] = {
            "loss": res["loss"],
            "perplexity": res["perplexity"],
            "segments": seg_counts.get(lang, 0),
            "tokens_scored": res["tokens_scored"],
        }
    return {
        "split_file": str(split_path),
        "segments": len(segments),
        "segments_by_language": seg_counts,
        "documents_in_manifest": documents_in_manifest,
        "overall": overall,
        "by_language": by_language,
        "skipped_languages": skipped,
        "note": "per-language loss re-classifies blank-line segments with "
                "the pipeline's script-ratio rule and scores each "
                "language as one concatenated stream; true document "
                "counts are in documents_in_manifest (from the dataset "
                "manifest). The test split holds few documents — "
                "per-language values are indicative, not precise.",
    }


def repetition_stats(text: str) -> Dict[str, Any]:
    """Cheap, honest repetition/collapse indicators (not a benchmark)."""
    tokens = text.split()
    n = len(tokens)
    if n == 0:
        return {"tokens": 0, "distinct_1": None, "distinct_2": None,
                "repeated_trigram_frac": None, "possible_collapse": None}
    d1 = len(set(tokens)) / n
    bigrams = list(zip(tokens, tokens[1:]))
    d2 = (len(set(bigrams)) / len(bigrams)) if bigrams else None
    trigrams = list(zip(tokens, tokens[1:], tokens[2:]))
    rep_tri = (1 - len(set(trigrams)) / len(trigrams)) if trigrams else None
    collapse = bool(d2 is not None and d2 < 0.5 and n >= 20)
    return {
        "tokens": n,
        "distinct_1": round(d1, 4),
        "distinct_2": round(d2, 4) if d2 is not None else None,
        "repeated_trigram_frac": round(rep_tri, 4) if rep_tri is not None else None,
        "possible_collapse": collapse,
    }


@torch.no_grad()
def generate_samples(
    model: torch.nn.Module,
    tokenizer,
    prompts: Optional[List[str]] = None,
    seed: int = 42,
    max_new_tokens: int = 120,
    temperature: float = 0.8,
    top_k: int = 40,
    device: str = "cpu",
) -> List[Dict[str, Any]]:
    """Seeded generation for each prompt + repetition stats of the output."""
    prompts = prompts if prompts is not None else DEFAULT_PROMPTS
    model.eval()
    samples: List[Dict[str, Any]] = []
    for i, prompt in enumerate(prompts):
        torch.manual_seed(seed + i)  # reproducible per (seed, prompt index)
        ids = tokenizer.encode(prompt)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(x, max_new_tokens=max_new_tokens,
                             temperature=temperature, top_k=top_k)
        text = tokenizer.decode(out[0].tolist())
        gen_only = text[len(prompt):] if text.startswith(prompt) else text
        samples.append({
            "prompt": prompt,
            "text": gen_only,
            "seed": seed + i,
            "repetition": repetition_stats(gen_only),
        })
    return samples


def extract_curves(log_path: Path) -> Dict[str, Any]:
    """Pull train/eval loss curves from a Phase-5/6 JSONL training log."""
    p = Path(log_path)
    if not p.is_file():
        return {"available": False,
                "reason": f"training log not found: {p}"}
    train: List[Dict[str, float]] = []
    evals: List[Dict[str, float]] = []
    run_meta: List[Dict[str, Any]] = []
    try:
        for line in p.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            # a step record can carry BOTH train_loss and eval_loss
            if "train_loss" in rec:
                train.append({"step": rec.get("step"),
                              "loss": round(rec["train_loss"], 6)})
            if "eval_loss" in rec:
                evals.append({"step": rec.get("step"),
                              "loss": round(rec["eval_loss"], 6)})
            if rec.get("type") == "run_start":
                run_meta.append({"max_steps": rec.get("max_steps"),
                                 "data_label": rec.get("data_label")})
    except (json.JSONDecodeError, OSError) as exc:
        return {"available": False, "reason": f"unreadable log: {exc}"}
    if not train:
        return {"available": False, "reason": "no step records in log"}
    return {"available": True, "train": train, "eval": evals,
            "runs": run_meta, "source": str(p)}


def model_status(data_label: str, step: int, schedule_max: int) -> str:
    """Never conflate random / partial / completed runs."""
    label = str(data_label or "")
    if not label.startswith("REAL_CORPUS"):
        return "not_a_trained_model"
    if step >= schedule_max:
        return "trained_to_schedule_completion"
    return "partially_trained"


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
