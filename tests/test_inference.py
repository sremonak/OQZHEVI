"""Phase-8 inference tests — CPU-only, offline, CI-safe.

Prove: honest refusal without a checkpoint (no third-party fallback,
ever), metadata headers before output, seeded reproducibility, prompt
styles, long-prompt safety, and interactive CLI behaviour.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from oqzhevi.inference import (
    complete,
    format_prompt,
    inference_status,
    load_for_inference,
    resolve_checkpoint,
)
from oqzhevi.model.config import ModelConfig
from oqzhevi.model.transformer import OQZHEVIModel

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = REPO_ROOT / "config" / "tokenizer.json"


def tiny_cfg(**kw) -> ModelConfig:
    base = dict(vocab_size=8192, block_size=32, n_layer=1, n_head=2,
                n_embd=32, dropout=0.0)
    base.update(kw)
    return ModelConfig(**base)


@pytest.fixture()
def fixture_ckpt(tmp_path: Path) -> Path:
    torch.manual_seed(0)
    p = tmp_path / "checkpoint_latest.pt"
    OQZHEVIModel(tiny_cfg()).save_checkpoint(
        p, step=5000, data_label="REAL_CORPUS fixture",
        train_loss=3.5, precision="fp32")
    return p


# --------------------------------------------------------------------- #
# Availability & honesty probes
# --------------------------------------------------------------------- #
def test_resolve_checkpoint_accepts_directory(tmp_path: Path) -> None:
    d = tmp_path / "ckpts"
    d.mkdir()
    assert resolve_checkpoint(d) == d / "checkpoint_latest.pt"
    f = tmp_path / "x.pt"
    assert resolve_checkpoint(f) == f


def test_status_missing_checkpoint_is_honest(tmp_path: Path) -> None:
    st = inference_status(tmp_path / "nope.pt")
    assert st["available"] is False
    assert "MODEL NOT TRAINED YET" in st["reason"]
    assert "no third-party fallback" in st["reason"]
    assert st["model_status"] == "not_a_trained_model"


def test_status_available_for_trained_fixture(fixture_ckpt: Path) -> None:
    st = inference_status(fixture_ckpt, schedule_max=5000)
    assert st["available"] is True
    assert st["model_status"] == "trained_to_schedule_completion"
    assert st["step"] == 5000
    assert st["data_label"] == "REAL_CORPUS fixture"


def test_status_rejects_synthetic_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(0)
    p = tmp_path / "synthetic.pt"
    OQZHEVIModel(tiny_cfg()).save_checkpoint(
        p, step=6, data_label="SYNTHETIC_FIXTURE (patterned tokens)")
    st = inference_status(p, schedule_max=100)
    assert st["available"] is False
    assert st["model_status"] == "not_a_trained_model"
    assert "not a trained run" in st["reason"]


def test_load_missing_raises_honest_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="MODEL NOT TRAINED YET"):
        load_for_inference(tmp_path / "absent.pt")
    with pytest.raises(FileNotFoundError, match="third-party"):
        load_for_inference(tmp_path / "absent.pt")


def test_load_missing_tokenizer_honest(fixture_ckpt: Path,
                                       tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="tokenizer not found"):
        load_for_inference(fixture_ckpt,
                           tokenizer_path=tmp_path / "no_tok.json")


# --------------------------------------------------------------------- #
# Completion: seeded, bounded, long-prompt safe
# --------------------------------------------------------------------- #
def test_completion_is_seed_reproducible(fixture_ckpt: Path) -> None:
    eng = load_for_inference(fixture_ckpt, tokenizer_path=TOKENIZER)
    a = complete(eng, "বাংলাদেশ", max_new_tokens=16, seed=11)
    b = complete(eng, "বাংলাদেশ", max_new_tokens=16, seed=11)
    assert a["text"] == b["text"]
    assert a["new_tokens"] == 16
    assert a["model_status"] == "trained_to_schedule_completion"
    assert a["step"] == 5000


def test_completion_respects_prompt_and_bounds(fixture_ckpt: Path) -> None:
    eng = load_for_inference(fixture_ckpt, tokenizer_path=TOKENIZER)
    r = complete(eng, "hello", max_new_tokens=8, temperature=0.0, seed=1)
    assert 0 < len(r["text"]) <= 400  # bounded output
    with pytest.raises(ValueError, match="empty"):
        complete(eng, "   ")
    with pytest.raises(ValueError, match="max_new_tokens"):
        complete(eng, "hi", max_new_tokens=0)


def test_long_prompt_is_truncated_safely(fixture_ckpt: Path) -> None:
    """Prompt longer than block_size must not crash (model windows it)."""
    eng = load_for_inference(fixture_ckpt, tokenizer_path=TOKENIZER)
    long_prompt = "word " * 500  # > block_size 32 tokens
    r = complete(eng, long_prompt, max_new_tokens=6, seed=3)
    assert r["new_tokens"] == 6


def test_qa_template_framing(fixture_ckpt: Path) -> None:
    eng = load_for_inference(fixture_ckpt, tokenizer_path=TOKENIZER,
                              prompt_style="qa")
    assert format_prompt("hi", "qa").startswith("User: hi")
    r = complete(eng, "কেমন আছো?", max_new_tokens=6, seed=5)
    assert "User:" in r["formatted_prompt"]
    assert "Assistant:" in r["formatted_prompt"]
    with pytest.raises(ValueError, match="prompt_style"):
        load_for_inference(fixture_ckpt, tokenizer_path=TOKENIZER,
                           prompt_style="nope")


def test_engine_header_carries_provenance(fixture_ckpt: Path) -> None:
    eng = load_for_inference(fixture_ckpt, tokenizer_path=TOKENIZER)
    h = eng.header
    assert h["model_status"] == "trained_to_schedule_completion"
    assert h["step"] == 5000
    assert "third-party" in h["honesty"]
    assert "Not a benchmark" in h["honesty"]


# --------------------------------------------------------------------- #
# CLI: refusals, header-before-output, interactive
# --------------------------------------------------------------------- #
def _run_gen(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "generate.py"), *args],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=300,
        input=stdin,
    )


def test_cli_refuses_without_checkpoint(tmp_path: Path) -> None:
    proc = _run_gen("--checkpoint", str(tmp_path / "missing.pt"),
                    "--prompt", "hi")
    assert proc.returncode == 1
    assert "MODEL NOT TRAINED YET" in proc.stderr
    assert "No third-party model will be used as a fallback" in proc.stderr
    assert "generated:" not in proc.stdout


def test_cli_status_probe(tmp_path: Path) -> None:
    proc = _run_gen("--status", "--checkpoint", str(tmp_path / "missing.pt"))
    assert proc.returncode == 1
    assert "available: False" in proc.stdout


def test_cli_generates_with_metadata_header(fixture_ckpt: Path,
                                            tmp_path: Path) -> None:
    out = tmp_path / "o.txt"
    proc = _run_gen("--checkpoint", str(fixture_ckpt), "--prompt", "hello",
                    "--max-new-tokens", "12", "--seed", "7")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    # header BEFORE generated text, with model_status visible
    assert proc.stdout.index("model_status : trained_to_schedule_completion") \
        < proc.stdout.index("generated:")
    assert "generated:" in proc.stdout
    assert "experimental output — not a benchmark" in proc.stdout

    # reproducibility of the CLI itself
    proc2 = _run_gen("--checkpoint", str(fixture_ckpt), "--prompt", "hello",
                     "--max-new-tokens", "12", "--seed", "7")
    body1 = proc.stdout.split("generated:", 1)[1]
    body2 = proc2.stdout.split("generated:", 1)[1]
    assert body1 == body2


def test_cli_requires_prompt_or_mode(fixture_ckpt: Path) -> None:
    proc = _run_gen("--checkpoint", str(fixture_ckpt))
    assert proc.returncode == 2
    assert "--prompt" in proc.stderr


def test_cli_interactive_chat(fixture_ckpt: Path) -> None:
    proc = _run_gen("--checkpoint", str(fixture_ckpt), "--interactive",
                    "--max-new-tokens", "8",
                    stdin="কেমন আছো?\nquit\n")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "oqzhevi>" in proc.stdout
    assert "chat ended after 1 turn" in proc.stdout


def test_cli_never_fabricates_status(fixture_ckpt: Path) -> None:
    """Output must always carry the honest label, never benchmark claims."""
    proc = _run_gen("--checkpoint", str(fixture_ckpt), "--prompt", "hi",
                    "--max-new-tokens", "8")
    assert "model_status=" in proc.stdout
    low = proc.stdout.lower()
    for forbidden in ("benchmark score", "state of the art", "sota"):
        assert forbidden not in low
