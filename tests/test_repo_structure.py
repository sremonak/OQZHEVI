"""Repository-structure tests — Phase 1.

These tests enforce the layout promised in README.md so later phases
cannot silently drop required files. CPU-only, no torch needed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PATHS = [
    "README.md",
    "LICENSE",
    "CONTRIBUTING.md",
    "AGENTS.md",
    "requirements.txt",
    "config/model_config.json",
    "config/training_config.json",
    "config/tokenizer.json",
    "config/tokenizer_report.json",
    "oqzhevi/data/pipeline.py",
    "oqzhevi/tokenizer/__init__.py",
    "datasets/review_sample.md",
    "tests/test_data_pipeline.py",
    "tests/test_tokenizer.py",
    "tests/test_notebooks.py",
    "tests/test_training_smoke.py",
    "tests/test_hardware_fulltrain.py",
    "tests/test_evaluation.py",
    "tests/test_inference.py",
    "oqzhevi/training/loop.py",
    "oqzhevi/training/hardware.py",
    "oqzhevi/evaluation/metrics.py",
    "oqzhevi/inference/engine.py",
    "docs/COLAB_TRAINING_BN.md",
    "docs/phases/phase_6.md",
    "docs/phases/phase_7.md",
    "docs/phases/phase_8.md",
    "docs/phases/phase_9.md",
    "docs/phases/phase_10.md",
    "docs/LIMITATIONS.md",
    "docs/ARTIFACTS_POLICY.md",
    "hf_space/README.md",
    "hf_space/Dockerfile",
    "hf_space/.dockerignore",
    "hf_space/banner.png",
    "app/main.py",
    "tests/test_app.py",
    "notebooks/README.md",
    "notebooks/01_environment_check.ipynb",
    "notebooks/02_dataset_preparation.ipynb",
    "notebooks/03_tokenizer_training.ipynb",
    "notebooks/04_train_oqzhevi.ipynb",
    "notebooks/05_model_evaluation.ipynb",
    "oqzhevi/__init__.py",
    "oqzhevi/model/__init__.py",
    "oqzhevi/model/config.py",
    "oqzhevi/model/transformer.py",
    "oqzhevi/model/attention.py",
    "oqzhevi/model/embeddings.py",
    "oqzhevi/tokenizer/__init__.py",
    "oqzhevi/data/__init__.py",
    "oqzhevi/training/__init__.py",
    "oqzhevi/evaluation/__init__.py",
    "oqzhevi/inference/__init__.py",
    "scripts/prepare_dataset.py",
    "scripts/train_tokenizer.py",
    "scripts/train.py",
    "scripts/evaluate.py",
    "scripts/generate.py",
    "datasets/README.md",
    "datasets/manifest.json",
    "docs/roadmap.md",
    "docs/free_resource_plan.md",
    ".github/workflows/ci.yml",
]

REQUIRED_DIRS = [
    "config",
    "oqzhevi/model",
    "oqzhevi/tokenizer",
    "oqzhevi/data",
    "oqzhevi/training",
    "oqzhevi/evaluation",
    "oqzhevi/inference",
    "scripts",
    "notebooks",
    "datasets",
    "tests",
    "docs",
    ".github/workflows",
]


@pytest.mark.parametrize("rel", REQUIRED_PATHS)
def test_required_file_exists(rel: str) -> None:
    assert (REPO_ROOT / rel).is_file(), f"Missing required file: {rel}"


@pytest.mark.parametrize("rel", REQUIRED_DIRS)
def test_required_dir_exists(rel: str) -> None:
    assert (REPO_ROOT / rel).is_dir(), f"Missing required directory: {rel}"


def test_license_is_mit() -> None:
    text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in text


def test_no_secret_files_committed() -> None:
    """No .env / credential files may exist anywhere in the tree."""
    offenders = [
        p for p in REPO_ROOT.rglob("*")
        if p.is_file()
        and p.name not in {".git"}
        and (
            p.name == ".env"
            or p.name.startswith(".env.")
            or p.suffix in {".pem", ".key"}
            or p.name in {"credentials", "credentials.json", "secrets.json"}
        )
        and ".git/" not in str(p.relative_to(REPO_ROOT)) + "/"
    ]
    # Ignore files inside .git entirely
    offenders = [p for p in offenders if ".git" not in p.relative_to(REPO_ROOT).parts]
    assert offenders == [], f"Secret-looking files must never be committed: {offenders}"


def test_hf_space_card_is_honest() -> None:
    """The Hugging Face Space card must carry the same honesty rules:
    not-a-benchmark, no third-party fallback, honest missing-ckpt
    behaviour — and the Dockerfile must listen on HF's port 8080."""
    card = (REPO_ROOT / "hf_space" / "README.md").read_text(encoding="utf-8")
    low = card.lower()
    assert "license: mit" in low
    assert "not a benchmark" in low
    assert "third-party" in low
    assert "model not trained yet" in low
    assert "trained_to_schedule_completion" in card   # real model_status
    dockerfile = (REPO_ROOT / "hf_space" / "Dockerfile").read_text(
        encoding="utf-8")
    assert 'EXPOSE 8080' in dockerfile
    assert '"--port", "8080"' in dockerfile   # uvicorn exec-form CMD
    assert "OQZHEVI_CHECKPOINT" in dockerfile


def test_readme_states_measured_training_status() -> None:
    """README must report the REAL training outcome with measured numbers
    (owner's free Colab T4 run, 2026-11-28) and must still claim no
    benchmarks — metrics are held-out loss on our own corpus only."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    low = readme.lower()
    # completed schedule + measured metrics (from the real JSONL log)
    assert "5000/5000" in readme
    assert "3.5120" in readme          # final train loss
    assert "4.2269" in readme          # eval loss @5000
    assert "3039.62" in readme         # measured elapsed seconds
    # the old "not trained" status must be gone now that it IS trained
    assert "no model has been trained" not in low
    # honesty preserved: no benchmark claims, ever (by design)
    assert "none — and none will ever be run" in low
    assert "not a benchmark" in low


def test_no_notebook_checkpoint_leftovers() -> None:
    leftovers = list(REPO_ROOT.rglob(".ipynb_checkpoints"))
    leftovers = [p for p in leftovers if ".git" not in p.relative_to(REPO_ROOT).parts]
    assert leftovers == [], f"Remove .ipynb_checkpoints dirs: {leftovers}"
