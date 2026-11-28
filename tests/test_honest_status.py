"""Phase-1 honesty tests.

The project must never imply that training has happened. These tests pin
the honest status of scripts and package metadata.
"""

from __future__ import annotations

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
    """Phase 2 ships the architecture — but no training artifacts may exist yet."""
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

    # No checkpoint/training artifact may exist anywhere in the repo.
    artifacts = [
        p for p in REPO_ROOT.rglob("*")
        if p.suffix in {".pt", ".pth", ".ckpt"} and ".git" not in p.parts
    ]
    assert artifacts == [], f"unexpected training artifacts: {artifacts}"


def test_train_script_check_config_passes() -> None:
    proc = _run("train.py", "--check-config")
    assert proc.returncode == 0, proc.stderr
    assert "nothing was trained" in proc.stdout
    assert "no model has been trained" in proc.stdout


def test_train_script_refuses_to_train() -> None:
    proc = _run("train.py")
    assert proc.returncode == 1
    assert "not implemented yet" in proc.stderr


def test_generate_reports_not_trained() -> None:
    proc = _run("generate.py", "--prompt", "hello")
    assert proc.returncode == 1
    assert "MODEL NOT TRAINED YET" in proc.stderr


def test_evaluate_reports_not_implemented() -> None:
    proc = _run("evaluate.py")
    assert proc.returncode == 1
    assert "not implemented" in proc.stderr


def test_scripts_support_help() -> None:
    """Every CLI must expose a working --help (argparse wiring intact)."""
    for script in ("prepare_dataset.py", "train_tokenizer.py", "train.py",
                   "evaluate.py", "generate.py"):
        proc = _run(script, "--help")
        assert proc.returncode == 0, f"{script} --help failed: {proc.stderr}"
        assert "usage" in proc.stdout.lower()
