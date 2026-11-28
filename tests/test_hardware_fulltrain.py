"""Phase-6 tests: hardware detection, memory safety, full-train CLI wiring.

CPU-only, offline, CI-safe: GPU paths are exercised through unit logic and
honest refusals — a real GPU run happens only in the owner's Colab/Kaggle
(manual, Bengali instructions in docs/COLAB_TRAINING_BN.md).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from oqzhevi.model.config import ModelConfig, TrainingConfig
from oqzhevi.model.transformer import OQZHEVIModel
from oqzhevi.training import synthetic_token_ids, train_loop
from oqzhevi.training.hardware import (
    detect_hardware,
    estimate_training_memory,
    memory_verdict,
    resolve_device_precision,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_CFG = REPO_ROOT / "config" / "training_config.json"


def tiny_cfg(**kw) -> ModelConfig:
    base = dict(vocab_size=256, block_size=32, n_layer=2, n_head=2,
                n_embd=64, dropout=0.0)
    base.update(kw)
    return ModelConfig(**base)


# --------------------------------------------------------------------- #
# Hardware & memory estimation
# --------------------------------------------------------------------- #
def test_detect_hardware_reports_measured_fields() -> None:
    hw = detect_hardware()
    for key in ("platform", "python", "cpu_count", "ram_gb", "cuda_available",
                "gpu_name", "vram_gb", "disk_free_gb"):
        assert key in hw, key
    assert isinstance(hw["cuda_available"], bool)
    if hw["cuda_available"]:
        assert hw["gpu_name"] and hw["vram_gb"] > 0
    # this sandbox/CI: RAM and CPU must be measurable (Linux)
    assert hw["cpu_count"] and hw["cpu_count"] >= 1
    assert hw["ram_gb"] is None or hw["ram_gb"] > 0


def test_memory_estimate_scales_and_is_labeled() -> None:
    cfg = tiny_cfg()
    e1 = estimate_training_memory(cfg, micro_batch=2, precision="fp32")
    e2 = estimate_training_memory(cfg, micro_batch=8, precision="fp32")
    assert e1["estimated"] is True            # never presented as measured
    assert e2["total_bytes"] > e1["total_bytes"]
    assert e1["total_bytes"] > 0
    e_fp16 = estimate_training_memory(cfg, micro_batch=8, precision="fp16")
    assert e_fp16["activations_bytes"] < e2["activations_bytes"]  # half-precision smaller


def test_memory_verdict_insufficient_refuses() -> None:
    cfg = tiny_cfg()
    est = estimate_training_memory(cfg, micro_batch=64, precision="fp32")
    fake_hw = {"vram_gb": 0.01, "ram_gb": 0.01}   # deliberately tiny device
    v = memory_verdict(est["total_bytes"], fake_hw, "cuda")
    assert v["status"] == "insufficient"
    assert "refusing" in v["reason"]
    # and plenty-big device is ok
    big = memory_verdict(est["total_bytes"], {"vram_gb": 80.0, "ram_gb": 100.0}, "cuda")
    assert big["status"] == "ok"


def test_memory_verdict_unknown_capacity() -> None:
    v = memory_verdict(1024, {"vram_gb": None, "ram_gb": None}, "cuda")
    assert v["status"] == "unknown"


def test_resolve_precision_cpu_is_always_fp32() -> None:
    cpu_hw = {"cuda_available": False}
    dev, prec, scaler = resolve_device_precision("auto", cpu_hw)
    assert (dev, prec, scaler) == ("cpu", "fp32", False)
    # even an explicit fp16 preference must not enable MP without CUDA
    dev, prec, scaler = resolve_device_precision("fp16", cpu_hw)
    assert (dev, prec) == ("cpu", "fp32")


def test_resolve_precision_cuda_paths() -> None:
    gpu_no_bf16 = {"cuda_available": True, "bf16_supported": False}
    assert resolve_device_precision("auto", gpu_no_bf16) == ("cuda", "fp16", True)
    assert resolve_device_precision("fp16", gpu_no_bf16) == ("cuda", "fp16", True)
    gpu_bf16 = {"cuda_available": True, "bf16_supported": True}
    assert resolve_device_precision("auto", gpu_bf16) == ("cuda", "bf16", False)
    assert resolve_device_precision("fp32", gpu_bf16) == ("cuda", "fp32", False)
    # bf16 preference falls back to fp16 when unsupported
    assert resolve_device_precision("bf16", gpu_no_bf16) == ("cuda", "fp16", True)


# --------------------------------------------------------------------- #
# Loop: precision guard, session guard, checkpoint rotation & auto-resume
# --------------------------------------------------------------------- #
def test_loop_refuses_mixed_precision_on_cpu() -> None:
    model = OQZHEVIModel(tiny_cfg())
    cfg = TrainingConfig.from_json(TRAIN_CFG)
    tokens = synthetic_token_ids(256, seed=0)
    with pytest.raises(ValueError, match="mixed precision requires CUDA"):
        train_loop(model, cfg, tokens, max_steps=1, device="cpu",
                   precision="fp16", announce=lambda *a, **k: None)


def test_loop_unknown_precision_rejected() -> None:
    model = OQZHEVIModel(tiny_cfg())
    cfg = TrainingConfig.from_json(TRAIN_CFG)
    tokens = synthetic_token_ids(256, seed=0)
    with pytest.raises(ValueError, match="unknown precision"):
        train_loop(model, cfg, tokens, max_steps=1, precision="int8",
                   announce=lambda *a, **k: None)


def test_loop_max_seconds_guard_stops_safely(tmp_path: Path) -> None:
    model = OQZHEVIModel(tiny_cfg())
    cfg = TrainingConfig.from_json(TRAIN_CFG)
    tokens = synthetic_token_ids(256, seed=0)
    log = tmp_path / "log.jsonl"
    ckpt_dir = tmp_path / "ckpts"
    r = train_loop(model, cfg, tokens, max_steps=1000, micro_batch=4,
                   base_lr=3e-3, warmup_steps=1, seed=1,
                   log_path=log, ckpt_dir=ckpt_dir, save_every=1000,
                   max_seconds=0.0,  # already expired -> stop after step 1
                   data_label="SYNTHETIC_FIXTURE_TEST",
                   announce=lambda *a, **k: None)
    assert r["stop_reason"] == "max_seconds"
    assert r["steps"] == 1
    assert (ckpt_dir / "checkpoint_latest.pt").is_file()  # guard saves too
    end = [json.loads(l) for l in log.read_text().splitlines() if "run_end" in l]
    assert end[-1]["stop_reason"] == "max_seconds"


def test_loop_checkpoint_rotation_keeps_last(tmp_path: Path) -> None:
    model = OQZHEVIModel(tiny_cfg())
    cfg = TrainingConfig.from_json(TRAIN_CFG)
    tokens = synthetic_token_ids(256, seed=0)
    ckpt_dir = tmp_path / "ckpts"
    train_loop(model, cfg, tokens, max_steps=6, micro_batch=4,
               base_lr=3e-3, warmup_steps=1, seed=2,
               ckpt_dir=ckpt_dir, save_every=2, ckpt_keep_last=2,
               data_label="SYNTHETIC_FIXTURE_TEST",
               announce=lambda *a, **k: None)
    step_files = sorted(p.name for p in ckpt_dir.glob("checkpoint_step*.pt"))
    assert step_files == ["checkpoint_step4.pt", "checkpoint_step6.pt"], step_files  # pruned 2 -> 4,6
    assert (ckpt_dir / "checkpoint_latest.pt").is_file()
    # latest + final are equal-step (final save after loop)
    _, _, payload = OQZHEVIModel.load_checkpoint(ckpt_dir / "checkpoint_latest.pt")
    assert payload["metadata"]["step"] == 6
    assert payload["metadata"]["data_label"] == "SYNTHETIC_FIXTURE_TEST"
    assert payload["metadata"]["precision"] == "fp32"


def test_loop_auto_resume_from_ckpt_dir(tmp_path: Path) -> None:
    cfg = TrainingConfig.from_json(TRAIN_CFG)
    tokens = synthetic_token_ids(256, seed=0)
    ckpt_dir = tmp_path / "ckpts"
    log2 = tmp_path / "run2.jsonl"

    m1 = OQZHEVIModel(tiny_cfg())
    train_loop(m1, cfg, tokens, max_steps=4, micro_batch=4, base_lr=3e-3,
               warmup_steps=1, seed=3, ckpt_dir=ckpt_dir, save_every=4,
               data_label="SYNTHETIC_FIXTURE_TEST",
               announce=lambda *a, **k: None)
    latest = ckpt_dir / "checkpoint_latest.pt"
    assert latest.is_file()

    m2 = OQZHEVIModel(tiny_cfg())  # replaced on resume
    r = train_loop(m2, cfg, tokens, max_steps=3, micro_batch=4, base_lr=3e-3,
                   warmup_steps=1, seed=3, ckpt_dir=ckpt_dir, save_every=3,
                   resume_from=latest, log_path=log2,
                   data_label="SYNTHETIC_FIXTURE_TEST",
                   announce=lambda *a, **k: None)
    assert r["resumed_from"] is not None
    _, _, payload = OQZHEVIModel.load_checkpoint(ckpt_dir / "checkpoint_latest.pt")
    assert payload["metadata"]["step"] == 7  # 4 + 3


def test_smoke_still_works_after_loop_upgrades(tmp_path: Path) -> None:
    """Phase-5 smoke path must survive Phase-6 loop changes."""
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "train.py"),
         "--smoke", "--fixture", "--max-steps", "6",
         "--log", str(tmp_path / "l.jsonl"),
         "--ckpt", str(tmp_path / "c.pt")],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=300,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SMOKE TEST PASSED" in proc.stdout


# --------------------------------------------------------------------- #
# CLI: --train honest refusals (CI never has a GPU or corpus)
# --------------------------------------------------------------------- #
def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "train.py"), *args],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=300,
    )


def test_train_refuses_without_gpu_unless_allow_cpu() -> None:
    hw = detect_hardware()
    if hw["cuda_available"]:
        pytest.skip("machine has a GPU; refusal path not reachable")
    proc = _run_cli("--train")
    assert proc.returncode == 3, proc.stdout + proc.stderr
    assert "no CUDA GPU detected" in proc.stderr
    assert "--allow-cpu" in proc.stderr
    assert "paid" in proc.stderr.lower()
    assert "COLAB_TRAINING_BN" in proc.stderr   # points at Bengali guide


def test_train_fixture_is_refused() -> None:
    proc = _run_cli("--train", "--fixture")
    assert proc.returncode == 2
    assert "REAL corpus" in proc.stderr or "REAL corpus" in proc.stdout


def test_train_allow_cpu_without_corpus_honest_error(tmp_path: Path) -> None:
    proc = _run_cli("--train", "--allow-cpu", "--resume", "never",
                    "--corpus", str(tmp_path / "missing.txt"),
                    "--out-dir", str(tmp_path / "ck"),
                    "--log", str(tmp_path / "log.jsonl"))
    # hardware+memory pass (est fits RAM), then corpus missing -> exit 2
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "prepare_dataset" in proc.stderr


def test_train_prints_measured_hardware_and_estimates(tmp_path: Path) -> None:
    proc = _run_cli("--train", "--allow-cpu", "--resume", "never",
                    "--corpus", str(tmp_path / "missing.txt"),
                    "--out-dir", str(tmp_path / "ck"),
                    "--log", str(tmp_path / "log.jsonl"))
    out = proc.stdout
    assert "HARDWARE (measured)" in out
    assert "ESTIMATED need" in out and "->" in out
    # CPU fallback note printed before the (missing-corpus) exit
    assert "running on CPU (--allow-cpu)" in out
    assert "fp32 only" in out
