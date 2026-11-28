"""Phase-1 honesty tests.

The project must never imply that training has happened. These tests pin
the honest status of scripts and package metadata.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def _run(script: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / script), *args],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=60,
    )


def test_package_version_exists() -> None:
    import oqzhevi

    assert oqzhevi.__version__ == "0.1.0"


def test_transformer_exists_but_nothing_is_trained() -> None:
    """Phase 2+ ships the architecture; Phases 5/6 add SMOKE and PARTIAL-RUN
    artifacts.

    Policy (Phase 6): full-run artifacts MAY exist locally (gitignored) but
    only with honest provenance — REAL_CORPUS data label, losses finite,
    within the declared schedule, run_end present. Synthetic-fixture data
    is allowed only under artifacts/smoke/. Git must never contain them.
    """
    import math

    import torch

    from oqzhevi.model.config import ModelConfig
    from oqzhevi.model.transformer import OQZHEVIModel

    cfg = ModelConfig(n_embd=32, n_head=2, n_layer=1, vocab_size=100,
                      block_size=16, dropout=0.0)
    torch.manual_seed(0)
    model_a = OQZHEVIModel(cfg)
    torch.manual_seed(1)
    model_b = OQZHEVIModel(cfg)
    # Weights are random and untrained: different seeds must differ.
    a = next(model_a.parameters())
    b = next(model_b.parameters())
    assert not torch.equal(a, b)

    # 1) Git must never contain training artifacts.
    tracked = subprocess.run(
        ["git", "ls-files", "artifacts/checkpoints", "artifacts/logs",
         "artifacts/smoke"],
        capture_output=True, text=True, cwd=REPO_ROOT,
    ).stdout.strip()
    assert tracked == "", f"training artifacts tracked by git: {tracked}"

    # 2) Any model files on disk must be provenance-checked:
    #    smoke-labeled paths OR full-run paths carrying REAL_CORPUS metadata.
    schedule_max = int(json.loads(
        (REPO_ROOT / "config" / "training_config.json").read_text()
    )["schedule"]["max_steps"])
    stray = [
        p for p in REPO_ROOT.rglob("*")
        if p.suffix in {".pt", ".pth", ".ckpt"} and ".git" not in p.parts
    ]
    for p in stray:
        rel = p.relative_to(REPO_ROOT)
        if rel.parts[:2] == ("artifacts", "smoke"):
            continue  # verified below
        if rel.parts[:2] == ("artifacts", "checkpoints"):
            _, _, payload = OQZHEVIModel.load_checkpoint(p)
            meta = payload.get("metadata", {})
            assert str(meta.get("data_label", "")).startswith("REAL_CORPUS"), (
                f"full-run checkpoint without REAL_CORPUS provenance: {rel}"
            )
            assert int(meta.get("step", 10**9)) <= schedule_max
            continue
        raise AssertionError(f"unexpected model artifact: {rel}")

    # 3) Full-run log, if present, must be a complete honest run record.
    full_log = REPO_ROOT / "artifacts" / "logs" / "train_log.jsonl"
    if full_log.is_file():
        records = [json.loads(line) for line in full_log.read_text().splitlines()]
        run_start = next(r for r in records if r.get("type") == "run_start")
        assert run_start["data_label"].startswith("REAL_CORPUS"), run_start
        assert run_start["max_steps"] <= schedule_max
        steps = [r for r in records if "train_loss" in r]
        assert steps, "run_start without any step records"
        assert all(math.isfinite(r["train_loss"]) for r in steps), (
            "non-finite loss in full-run log"
        )
        ends = [r for r in records if r.get("type") == "run_end"]
        last_step = max((r.get("step", 0) for r in steps), default=0)
        if ends:
            assert ends[-1].get("stop_reason") in {"max_steps_reached", "max_seconds"}
        else:
            # a live run has no run_end yet — only legal while still below max
            assert last_step < run_start["max_steps"], (
                "run reached max_steps but never wrote run_end"
            )

    # 3) If a smoke checkpoint exists, it must declare smoke/fixture provenance
    #    and only a few steps (never full-run scale).
    smoke_ckpt = REPO_ROOT / "artifacts" / "smoke" / "smoke_checkpoint.pt"
    if smoke_ckpt.is_file():
        _, _, payload = OQZHEVIModel.load_checkpoint(smoke_ckpt)
        meta = payload.get("metadata", {})
        assert "SYNTHETIC_FIXTURE" in str(meta.get("data_label", "")) or \
               "REAL_CORPUS" in str(meta.get("data_label", "")), meta
        assert int(meta.get("step", 10**9)) <= 100, (
            "smoke checkpoint claims more than 100 steps — that is not a smoke test"
        )


def test_train_script_check_config_passes() -> None:
    proc = _run("train.py", "--check-config")
    assert proc.returncode == 0, proc.stderr
    assert "nothing was trained" in proc.stdout
    assert "no model has been trained" in proc.stdout


def test_train_script_refuses_to_train() -> None:
    """No explicit mode => refuse (accidental-run protection)."""
    proc = _run("train.py")
    assert proc.returncode == 1
    assert "refusing to run without an explicit mode" in proc.stderr
    assert "--train" in proc.stderr and "--smoke" in proc.stderr


def test_generate_reports_not_trained() -> None:
    proc = _run("generate.py", "--prompt", "hello")
    ckpt_exists = (REPO_ROOT / "artifacts" / "checkpoints"
                   / "checkpoint_latest.pt").is_file()
    combined = proc.stdout + proc.stderr
    if ckpt_exists:
        # A (partial) checkpoint exists now — generate must NOT pretend to
        # generate: Phase 8 loader is still unimplemented, and it says so.
        assert "inference loader is not implemented" in combined, combined
        assert "MODEL NOT TRAINED" not in combined  # state changed: no ckpt-free lie
    else:
        assert proc.returncode == 1
        assert "MODEL NOT TRAINED YET" in proc.stderr
    # in neither case does it emit fabricated model output
    assert "generated:" not in combined.lower()


def test_evaluate_refuses_without_checkpoint() -> None:
    """Phase 7: evaluation exists but must refuse (exit 1) with an honest
    message when no checkpoint is supplied — never invent numbers."""
    proc = _run("evaluate.py", "--checkpoint", "does/not/exist.pt")
    assert proc.returncode == 1
    assert "CHECKPOINT NOT FOUND" in proc.stderr
    assert "no evaluation numbers" in proc.stderr


def test_scripts_support_help() -> None:
    """Every CLI must expose a working --help (argparse wiring intact)."""
    for script in ("prepare_dataset.py", "train_tokenizer.py", "train.py",
                   "evaluate.py", "generate.py"):
        proc = _run(script, "--help")
        assert proc.returncode == 0, f"{script} --help failed: {proc.stderr}"
        assert "usage" in proc.stdout.lower()
