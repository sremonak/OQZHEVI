"""Phase-5 CPU smoke tests — prove the training pipeline works.

All tests run on CPU with tiny models/fixture tokens (CI has no corpus,
no GPU, and no network). Losses checked here are REAL forward/backward
results — small, honest pipeline proofs, never "training completed".
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from oqzhevi.model.config import ModelConfig, TrainingConfig
from oqzhevi.model.transformer import OQZHEVIModel
from oqzhevi.training import (
    load_token_ids,
    lr_at,
    sample_batch,
    synthetic_token_ids,
    train_loop,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_CFG = REPO_ROOT / "config" / "training_config.json"


def tiny_model(seed: int = 0) -> tuple:
    cfg = ModelConfig(vocab_size=256, block_size=32, n_layer=2, n_head=2,
                      n_embd=64, dropout=0.0)
    torch.manual_seed(seed)
    return OQZHEVIModel(cfg), cfg


def tiny_train_cfg() -> TrainingConfig:
    return TrainingConfig.from_json(TRAIN_CFG)


# --------------------------------------------------------------------- #
# Unit: schedule, batching, synthetic data
# --------------------------------------------------------------------- #
def test_lr_schedule_warmup_then_cosine() -> None:
    base, warm, total = 1e-3, 10, 100
    warmup_vals = [lr_at(s, base, warm, total) for s in range(warm)]
    assert all(v > 0 for v in warmup_vals)
    assert warmup_vals[0] == pytest.approx(base * 1 / warm)
    assert warmup_vals[-1] == pytest.approx(base)  # reaches base at end of warmup
    # strictly increasing during warmup
    assert all(b > a for a, b in zip(warmup_vals, warmup_vals[1:]))
    # cosine phase decays toward base * min_lr_ratio
    post = [lr_at(s, base, warm, total) for s in range(warm, total)]
    assert post[0] >= post[-1]
    assert post[-1] >= base * 0.1 - 1e-9
    # never negative or NaN
    assert all(math.isfinite(v) and v > 0 for v in post)


def test_sample_batch_shapes_and_shift() -> None:
    tokens = torch.arange(1000)
    g = torch.Generator().manual_seed(0)
    x, y = sample_batch(tokens, block_size=16, batch_size=4, generator=g)
    assert x.shape == (4, 16) and y.shape == (4, 16)
    assert torch.equal(y[:, :-1], x[:, 1:])       # y is x shifted by one
    assert torch.equal(y[:, -1], x[:, -1] + 1)    # next token in arange stream


def test_sample_batch_rejects_too_short_stream() -> None:
    with pytest.raises(ValueError, match="shorter"):
        sample_batch(torch.arange(10), block_size=32, batch_size=1)


def test_synthetic_tokens_are_fixture_labeled_learnable() -> None:
    a = synthetic_token_ids(256, seed=7)
    b = synthetic_token_ids(256, seed=7)
    assert torch.equal(a, b)          # deterministic
    c = synthetic_token_ids(256, seed=8)
    assert not torch.equal(a, c)      # seed matters
    # motif repeats -> learnable structure exists
    motif_len = 64
    assert torch.equal(a[:motif_len], a[motif_len:2 * motif_len])


def test_load_token_ids_missing_file_honest_error(tmp_path: Path) -> None:
    class FakeTok:
        def encode(self, text):  # pragma: no cover - never reached
            return [1]
    with pytest.raises(FileNotFoundError, match="prepare_dataset"):
        load_token_ids(tmp_path / "missing.txt", FakeTok())


# --------------------------------------------------------------------- #
# Loop: loss decreases, logs are real, checkpointing works
# --------------------------------------------------------------------- #
def test_loop_loss_decreases_on_fixture() -> None:
    model, _ = tiny_model()
    cfg = tiny_train_cfg()
    tokens = synthetic_token_ids(256, n_tokens=40_000, seed=0)
    result = train_loop(
        model, cfg, tokens,
        device="cpu", max_steps=40, micro_batch=8, grad_accum=1,
        base_lr=3e-3, warmup_steps=5, seed=42,
        data_label="SYNTHETIC_FIXTURE_TEST",
        announce=lambda *a, **k: None,
    )
    assert result["all_finite"], result
    assert math.isfinite(result["first_loss"]) and math.isfinite(result["final_loss"])
    assert result["final_loss"] < result["first_loss"] * 0.7, (
        f"fixture loss should drop fast: {result['first_loss']:.3f} -> {result['final_loss']:.3f}"
    )
    assert result["decreased"] is True


def test_loop_writes_real_jsonl_log(tmp_path: Path) -> None:
    model, _ = tiny_model()
    cfg = tiny_train_cfg()
    tokens = synthetic_token_ids(256, seed=0)
    log = tmp_path / "log.jsonl"
    train_loop(model, cfg, tokens,
               device="cpu", max_steps=6, micro_batch=4,
               base_lr=3e-3, warmup_steps=2, seed=1,
               log_path=log, data_label="SYNTHETIC_FIXTURE_TEST",
               announce=lambda *a, **k: None)
    lines = [json.loads(l) for l in log.read_text().splitlines()]
    assert lines[0]["type"] == "run_start"
    assert lines[0]["data_label"] == "SYNTHETIC_FIXTURE_TEST"
    assert lines[0]["model_parameters"] > 0
    steps = [l for l in lines if "step" in l]
    assert len(steps) == 6
    assert [l["step"] for l in steps] == list(range(1, 7))          # monotonic
    assert all(math.isfinite(l["train_loss"]) for l in steps)        # finite, real
    assert all(0 <= l["lr"] for l in steps)
    assert lines[-1]["type"] == "run_end"
    assert math.isfinite(lines[-1]["final_loss"])


def test_loop_checkpoint_and_resume(tmp_path: Path) -> None:
    cfg = tiny_train_cfg()
    tokens = synthetic_token_ids(256, seed=0)
    ckpt = tmp_path / "ckpt.pt"
    log1 = tmp_path / "run1.jsonl"

    model1, _ = tiny_model()
    r1 = train_loop(model1, cfg, tokens, device="cpu", max_steps=8,
                    micro_batch=4, base_lr=3e-3, warmup_steps=2, seed=5,
                    log_path=log1, ckpt_path=ckpt, save_every=8,
                    data_label="SYNTHETIC_FIXTURE_TEST",
                    announce=lambda *a, **k: None)
    assert ckpt.is_file()

    # reload and continue for 4 more steps
    model2, _ = tiny_model()  # placeholder weights; loop replaces from ckpt
    log2 = tmp_path / "run2.jsonl"
    r2 = train_loop(model2, cfg, tokens, device="cpu", max_steps=4,
                    micro_batch=4, base_lr=3e-3, warmup_steps=2, seed=5,
                    log_path=log2, ckpt_path=tmp_path / "ckpt2.pt",
                    resume_from=ckpt,
                    data_label="SYNTHETIC_FIXTURE_TEST",
                    announce=lambda *a, **k: None)
    assert r2["resumed_from"] is not None
    assert r2["all_finite"]
    # resumed run logged its own steps 1-4 continuing logically from step 8
    payload = json.loads(log2.read_text().splitlines()[0])
    assert payload["resumed_from"] is not None


def test_loop_checkpoint_reproduces_logits(tmp_path: Path) -> None:
    cfg = tiny_train_cfg()
    tokens = synthetic_token_ids(256, seed=0)
    ckpt = tmp_path / "c.pt"
    model, _ = tiny_model()
    train_loop(model, cfg, tokens, device="cpu", max_steps=5, micro_batch=4,
               base_lr=3e-3, seed=3, ckpt_path=ckpt, save_every=5,
               data_label="SYNTHETIC_FIXTURE_TEST",
               announce=lambda *a, **k: None)
    loaded, _, payload = OQZHEVIModel.load_checkpoint(ckpt)
    assert payload["metadata"]["step"] == 5
    assert payload["metadata"]["data_label"] == "SYNTHETIC_FIXTURE_TEST"
    model.eval(); loaded.eval()
    x = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        a, _ = model(x)
        b, _ = loaded(x)
    assert torch.allclose(a, b, atol=1e-6)


def test_loop_reproducible_with_same_seed() -> None:
    cfg = tiny_train_cfg()
    tokens = synthetic_token_ids(256, seed=0)
    losses = []
    for _ in range(2):
        model, _ = tiny_model(seed=0)
        r = train_loop(model, cfg, tokens, device="cpu", max_steps=5,
                       micro_batch=4, base_lr=3e-3, warmup_steps=1, seed=99,
                       data_label="SYNTHETIC_FIXTURE_TEST",
                       announce=lambda *a, **k: None)
        losses.append((r["first_loss"], r["final_loss"]))
    assert losses[0] == losses[1], f"same seed must give identical losses: {losses}"


def test_loop_gradient_accumulation_runs() -> None:
    model, _ = tiny_model()
    cfg = tiny_train_cfg()
    tokens = synthetic_token_ids(256, seed=0)
    r = train_loop(model, cfg, tokens, device="cpu", max_steps=6,
                   micro_batch=4, grad_accum=3, base_lr=3e-3, warmup_steps=2,
                   seed=11, data_label="SYNTHETIC_FIXTURE_TEST",
                   announce=lambda *a, **k: None)
    assert r["all_finite"] and r["decreased"]


def test_loop_rejects_nonpositive_settings() -> None:
    model, _ = tiny_model()
    cfg = tiny_train_cfg()
    tokens = synthetic_token_ids(256, seed=0)
    with pytest.raises(ValueError):
        train_loop(model, cfg, tokens, max_steps=0, announce=lambda *a, **k: None)


# --------------------------------------------------------------------- #
# CLI: --smoke --fixture (what CI runs), default refusal intact
# --------------------------------------------------------------------- #
def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "train.py"), *args],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=300,
    )


def test_smoke_cli_fixture_passes(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    ckpt = tmp_path / "ckpt.pt"
    proc = _run_cli("--smoke", "--fixture", "--max-steps", "12",
                    "--log", str(log), "--ckpt", str(ckpt))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SMOKE TEST PASSED" in proc.stdout
    assert "SYNTHETIC_FIXTURE" in proc.stdout
    assert "NOT real training data" in proc.stdout or "not training" in proc.stdout.lower()
    assert log.is_file() and ckpt.is_file()
    assert "no model has been trained" in proc.stdout.lower() or "NOT trained" in proc.stdout


def test_smoke_cli_resume_continues(tmp_path: Path) -> None:
    log1, log2 = tmp_path / "l1.jsonl", tmp_path / "l2.jsonl"
    ckpt = tmp_path / "c.pt"
    first = _run_cli("--smoke", "--fixture", "--max-steps", "6",
                     "--log", str(log1), "--ckpt", str(ckpt))
    assert first.returncode == 0, first.stdout + first.stderr
    second = _run_cli("--smoke", "--fixture", "--max-steps", "4",
                      "--log", str(log2), "--ckpt", str(tmp_path / "c2.pt"),
                      "--resume", str(ckpt))
    assert second.returncode == 0, second.stdout + second.stderr
    assert "resumed from" in second.stdout
    start = json.loads(log2.read_text().splitlines()[0])
    assert start["resumed_from"] is not None and start["resumed_from"].endswith("c.pt")


def test_smoke_real_corpus_missing_fails_honestly(tmp_path: Path) -> None:
    proc = _run_cli("--smoke", "--corpus", str(tmp_path / "nope.txt"))
    assert proc.returncode == 2
    assert "prepare_dataset" in proc.stderr


def test_default_still_refuses_full_training() -> None:
    """Default invocation must still refuse — training needs --train."""
    proc = _run_cli()
    assert proc.returncode == 1
    assert "refusing to run without an explicit mode" in proc.stderr
    assert "--train" in proc.stderr
