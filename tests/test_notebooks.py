"""Notebook integrity tests (Phase 4) — parse-only, CPU, no execution.

Notebooks are validated as nbformat JSON: structure, cleanliness (no
committed outputs), honesty markers, and absence of secrets. Cells are
never executed in CI (they may clone repos / need a notebook runtime).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = REPO_ROOT / "notebooks"
NOTEBOOKS = sorted(NOTEBOOK_DIR.glob("*.ipynb"))

EXPECTED = [
    "01_environment_check.ipynb",
    "02_dataset_preparation.ipynb",
    "03_tokenizer_training.ipynb",
    "04_train_oqzhevi.ipynb",
    "05_model_evaluation.ipynb",
]

SECRET_PATTERNS = re.compile(
    r"(AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|"
    r"hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY)"
)


def _load(name: str) -> dict:
    return json.loads((NOTEBOOK_DIR / name).read_text(encoding="utf-8"))


def test_all_five_notebooks_exist() -> None:
    found = [p.name for p in NOTEBOOKS]
    for name in EXPECTED:
        assert name in found, f"missing notebook {name}"


@pytest.mark.parametrize("name", EXPECTED)
def test_valid_nbformat(name: str) -> None:
    nb = _load(name)
    assert nb["nbformat"] == 4
    assert nb["metadata"]["kernelspec"]["name"] == "python3"
    assert len(nb["cells"]) >= 3
    kinds = {c["cell_type"] for c in nb["cells"]}
    assert "markdown" in kinds and "code" in kinds
    for cell in nb["cells"]:
        assert cell.get("id"), "every cell needs an id (nbformat 4.5)"
        assert isinstance(cell["source"], list) and cell["source"], "cell source must be a line list"


@pytest.mark.parametrize("name", EXPECTED)
def test_notebooks_committed_clean(name: str) -> None:
    """No execution outputs or counts may be committed."""
    nb = _load(name)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [], f"{name}: outputs must be empty"
            assert cell["execution_count"] is None, f"{name}: execution_count must be null"


@pytest.mark.parametrize("name", EXPECTED)
def test_no_secrets_in_notebooks(name: str) -> None:
    text = (NOTEBOOK_DIR / name).read_text(encoding="utf-8")
    assert not SECRET_PATTERNS.search(text), f"{name} looks to contain a credential"


@pytest.mark.parametrize("name", EXPECTED)
def test_platform_adaptive_and_free_tier_aware(name: str) -> None:
    text = (NOTEBOOK_DIR / name).read_text(encoding="utf-8")
    assert "colab" in text and "kaggle" in text, f"{name} must detect Colab AND Kaggle"
    assert "OQZHEVI" in text


def test_notebook_01_has_hardware_probe_and_verdict() -> None:
    nb = _load("01_environment_check.ipynb")
    text = "".join("".join(c["source"]) for c in nb["cells"])
    assert "cuda" in text and "MemTotal" in text  # GPU + RAM probes
    assert "paid" in text.lower()  # never starts a paid runtime


def test_notebook_02_prints_measured_stats_only() -> None:
    nb = _load("02_dataset_preparation.ipynb")
    text = "".join("".join(c["source"]) for c in nb["cells"])
    assert "manifest" in text and "statistics" in text
    assert "prepare_dataset.py" in text


def test_notebook_03_verifies_shipped_tokenizer() -> None:
    nb = _load("03_tokenizer_training.ipynb")
    text = "".join("".join(c["source"]) for c in nb["cells"])
    assert "config/tokenizer.json" in text
    assert "roundtrip" in text or "lossless" in text


def test_notebook_04_reports_measured_training_status() -> None:
    """Notebook 04 must state the real completed-run numbers (owner's T4)
    and that weights start randomly — never a pretrained model."""
    nb = _load("04_train_oqzhevi.ipynb")
    text = "".join("".join(c["source"]) for c in nb["cells"]).lower()
    assert "training complete" in text
    assert "5000/5000" in text
    assert "3.5120" in text and "4.2269" in text  # measured losses
    assert "randomly" in text  # must state weights are random
    assert "no model has been trained" not in text  # status changed: it IS


def test_notebook_05_reports_not_trained() -> None:
    """Notebook 05 keeps the honest no-checkpoint fallback AND ships the
    Phase-7 evaluation cells (Drive checkpoint → evaluate.py → report)."""
    nb = _load("05_model_evaluation.ipynb")
    text = "".join("".join(c["source"]) for c in nb["cells"])
    assert "MODEL NOT TRAINED YET" in text          # honest fallback branch
    assert "won't" in text or "will not" in text or "none will be invented" in text
    # Phase-7 evaluation cells
    assert "scripts/evaluate.py" in text
    assert "scripts/generate.py" in text      # Phase-8 chat cell
    assert "model_status" in text
    assert "eval_report" in text
    assert "not a benchmark" in text.lower() or "বেঞ্চমার্ক" in text


def test_notebooks_readme_covers_both_platforms() -> None:
    readme = (NOTEBOOK_DIR / "README.md").read_text(encoding="utf-8").lower()
    assert "colab" in readme and "kaggle" in readme
    assert "বাংলা" in (NOTEBOOK_DIR / "README.md").read_text(encoding="utf-8")
    assert "internet" in readme  # Kaggle toggle documented


@pytest.mark.parametrize("name", EXPECTED)
def test_every_code_cell_is_valid_python(name: str) -> None:
    """Static compile check: mask IPython magics (!/%) then ast.parse each cell."""
    import ast

    nb = _load(name)
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        masked_lines = []
        for line in "".join(cell["source"]).split("\n"):
            stripped = line.lstrip()
            if stripped.startswith("!") or stripped.startswith("%"):
                indent = line[: len(line) - len(stripped)]
                masked_lines.append(f"{indent}...")  # placeholder expression
            else:
                masked_lines.append(line)
        src = "\n".join(masked_lines)
        try:
            ast.parse(src)
        except SyntaxError as exc:
            pytest.fail(f"{name} cell #{i} has invalid Python: {exc}")
