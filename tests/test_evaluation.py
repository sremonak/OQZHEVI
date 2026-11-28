"""Phase-7 evaluation tests — CPU-only, offline, CI-safe.

Real-corpus numbers come from actual runs (local smoke or the owner's
Colab); these tests prove the machinery: determinism, language grouping,
repetition detection, seeded generation, curve extraction, status
labelling, and honest CLI refusals.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from oqzhevi.evaluation import (
    compute_loss,
    evaluate_split,
    extract_curves,
    generate_samples,
    model_status,
    perplexity,
    repetition_stats,
)
from oqzhevi.model.config import ModelConfig
from oqzhevi.model.transformer import OQZHEVIModel
from oqzhevi.tokenizer import OqzheviTokenizer
from oqzhevi.training import synthetic_token_ids

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = REPO_ROOT / "config" / "tokenizer.json"


def tiny_cfg(**kw) -> ModelConfig:
    base = dict(vocab_size=8192, block_size=16, n_layer=1, n_head=2,
                n_embd=32, dropout=0.0)
    base.update(kw)
    return ModelConfig(**base)


@pytest.fixture(scope="module")
def tok() -> OqzheviTokenizer:
    return OqzheviTokenizer.from_file(TOKENIZER_PATH)


# --------------------------------------------------------------------- #
# Loss / perplexity / determinism
# --------------------------------------------------------------------- #
def test_compute_loss_is_deterministic() -> None:
    torch.manual_seed(0)
    model = OQZHEVIModel(tiny_cfg())
    tokens = synthetic_token_ids(8192, n_tokens=4000, seed=1)
    a = compute_loss(model, tokens, block_size=16)
    b = compute_loss(model, tokens, block_size=16)
    assert a["loss"] == b["loss"]
    assert a["tokens_scored"] == b["tokens_scored"]
    assert math.isfinite(a["loss"])
    assert a["deterministic"] is True


def test_loss_scales_with_training_on_fixture() -> None:
    """Overfitting a tiny stream must lower the measured eval loss —
    otherwise the metric is broken."""
    torch.manual_seed(0)
    model = OQZHEVIModel(tiny_cfg())
    tokens = synthetic_token_ids(8192, n_tokens=2000, seed=2)
    before = compute_loss(model, tokens, 16)["loss"]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(30):
        x = tokens[:16 * 8].view(8, 16)
        y = tokens[1:16 * 8 + 1].view(8, 16)
        _, loss = model(x, y)
        opt.zero_grad(); loss.backward(); opt.step()
    after = compute_loss(model, tokens, 16)["loss"]
    assert after < before * 0.7, (before, after)


def test_perplexity_is_exp_and_guarded() -> None:
    assert perplexity(0.0) == 1.0
    assert abs(perplexity(math.log(10)) - 10.0) < 1e-9
    assert perplexity(800.0) is None       # overflow guard
    assert perplexity(float("nan")) is None


def test_compute_loss_rejects_too_short_stream() -> None:
    model = OQZHEVIModel(tiny_cfg())
    with pytest.raises(ValueError, match="too short"):
        compute_loss(model, torch.arange(5), block_size=16)


# --------------------------------------------------------------------- #
# Status labelling (random / partial / completed never conflated)
# --------------------------------------------------------------------- #
def test_model_status_labels() -> None:
    assert model_status("REAL_CORPUS x", 5000, 5000) == \
        "trained_to_schedule_completion"
    assert model_status("REAL_CORPUS x", 4999, 5000) == "partially_trained"
    assert model_status("REAL_CORPUS x", 20, 5000) == "partially_trained"
    assert model_status("SYNTHETIC_FIXTURE (patterned...)", 6, 100) == \
        "not_a_trained_model"
    assert model_status("unspecified", 5000, 5000) == "not_a_trained_model"


# --------------------------------------------------------------------- #
# Repetition / collapse detection
# --------------------------------------------------------------------- #
def test_repetition_detects_collapse() -> None:
    collapsed = " ".join(["আমি বাংলায় কথা বলি"] * 40)
    r = repetition_stats(collapsed)
    assert r["possible_collapse"] is True
    assert r["repeated_trigram_frac"] > 0.9
    assert r["distinct_2"] is not None and r["distinct_2"] < 0.2

    varied = ("the quick brown fox jumps over the lazy dog while "
              "spectral geodesics bend around silent lithium towers "
              "beneath a copper sky").split()
    r2 = repetition_stats(" ".join(varied))
    # even doubled, a varied vocabulary keeps distinct-2 far from collapse
    assert r2["distinct_2"] > 0.6
    assert r2["possible_collapse"] is False


def test_repetition_empty_text_is_honest() -> None:
    r = repetition_stats("")
    assert r["tokens"] == 0
    assert r["distinct_1"] is None and r["possible_collapse"] is None


# --------------------------------------------------------------------- #
# Seeded generation
# --------------------------------------------------------------------- #
def test_generation_is_seed_reproducible(tok) -> None:
    torch.manual_seed(0)
    model = OQZHEVIModel(tiny_cfg())
    a = generate_samples(model, tok, prompts=["বাংলাদেশ"], seed=7,
                         max_new_tokens=12, device="cpu")
    b = generate_samples(model, tok, prompts=["বাংলাদেশ"], seed=7,
                         max_new_tokens=12, device="cpu")
    assert a[0]["text"] == b[0]["text"]
    assert a[0]["repetition"]["tokens"] > 0
    assert len(a[0]["text"]) > 0


# --------------------------------------------------------------------- #
# Learning curves from a training log
# --------------------------------------------------------------------- #
def test_extract_curves_from_jsonl(tmp_path: Path) -> None:
    log = tmp_path / "train_log.jsonl"
    log.write_text("\n".join([
        json.dumps({"type": "run_start", "max_steps": 10,
                    "data_label": "REAL_CORPUS x"}),
        json.dumps({"step": 1, "train_loss": 9.0}),
        json.dumps({"step": 2, "train_loss": 8.0, "eval_loss": 8.5}),
        json.dumps({"type": "run_end", "stop_reason": "max_steps_reached"}),
    ]), encoding="utf-8")
    c = extract_curves(log)
    assert c["available"] is True
    assert len(c["train"]) == 2
    assert c["eval"] == [{"step": 2, "loss": 8.5}]
    assert c["runs"][0]["data_label"] == "REAL_CORPUS x"


def test_extract_curves_missing_file_is_honest(tmp_path: Path) -> None:
    c = extract_curves(tmp_path / "nope.jsonl")
    assert c["available"] is False
    assert "not found" in c["reason"]


# --------------------------------------------------------------------- #
# Per-language split evaluation (real tokenizer, tmp corpus)
# --------------------------------------------------------------------- #
def test_evaluate_split_groups_languages(tmp_path: Path, tok) -> None:
    bn_doc = "বাংলাদেশ একটি সুন্দর দেশ। " * 40
    en_doc = "Bangladesh is a beautiful country with rivers. " * 40
    split = tmp_path / "test.txt"
    split.write_text(bn_doc + "\n\n" + en_doc + "\n", encoding="utf-8")
    torch.manual_seed(0)
    model = OQZHEVIModel(tiny_cfg())
    res = evaluate_split(model, split, tok, block_size=16, device="cpu",
                         documents_in_manifest=2)
    assert res["segments"] == 2
    assert set(res["by_language"]) == {"bn", "en"}
    for r in res["by_language"].values():
        assert math.isfinite(r["loss"])
        assert r["tokens_scored"] > 0
    assert math.isfinite(res["overall"]["loss"])
    assert res["segments_by_language"] == {"bn": 1, "en": 1}
    assert res["documents_in_manifest"] == 2


# --------------------------------------------------------------------- #
# CLI: honest refusals + full report on a fixture checkpoint
# --------------------------------------------------------------------- #
def _run_eval(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "evaluate.py"), *args],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=600,
    )


def test_evaluate_refuses_without_checkpoint(tmp_path: Path) -> None:
    proc = _run_eval("--checkpoint", str(tmp_path / "missing.pt"))
    assert proc.returncode == 1
    assert "CHECKPOINT NOT FOUND" in proc.stderr
    assert "no evaluation numbers" in proc.stderr


def test_evaluate_refuses_without_corpus(tmp_path: Path) -> None:
    # a real checkpoint file, but no corpus dir
    torch.manual_seed(0)
    ckpt = tmp_path / "c.pt"
    OQZHEVIModel(tiny_cfg()).save_checkpoint(
        ckpt, step=1, data_label="REAL_CORPUS x", train_loss=9.0)
    proc = _run_eval("--checkpoint", str(ckpt),
                     "--data-dir", str(tmp_path / "nodata"))
    assert proc.returncode == 2
    assert "CORPUS NOT FOUND" in proc.stderr
    assert "evaluation numbers" in proc.stderr.lower()


def _make_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Checkpoint (REAL_CORPUS, step 5000) + corpus dir + tokenizer copy."""
    torch.manual_seed(0)
    ckpt = tmp_path / "ckpt.pt"
    OQZHEVIModel(tiny_cfg()).save_checkpoint(
        ckpt, step=5000, data_label="REAL_CORPUS tmp-fixture",
        train_loss=3.5, precision="fp32")
    data = tmp_path / "data"
    data.mkdir()
    (data / "test.txt").write_text(
        "বাংলাদেশ একটি সুন্দর দেশ। " * 40 + "\n\n" +
        "Bangladesh is a beautiful country with rivers. " * 40 + "\n",
        encoding="utf-8")
    return ckpt, data, tmp_path / "report.json"


def test_evaluate_cli_full_report_and_reproducibility(tmp_path: Path) -> None:
    ckpt, data, report = _make_fixture(tmp_path)
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps({"step": 1, "train_loss": 9.0}) + "\n",
                   encoding="utf-8")
    proc = _run_eval("--checkpoint", str(ckpt), "--data-dir", str(data),
                     "--report", str(report), "--log", str(log),
                     "--split", "test", "--max-new-tokens", "16")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rep = json.loads(report.read_text(encoding="utf-8"))
    assert rep["schema"] == "oqzhevi_eval_report/v1"
    assert rep["model_status"] == "trained_to_schedule_completion"
    assert rep["checkpoint"]["step"] == 5000
    loss1 = rep["metrics"]["overall"]["loss"]
    assert math.isfinite(loss1)
    assert set(rep["metrics"]["by_language"]) == {"bn", "en"}
    assert len(rep["generation"]["samples"]) >= 2
    assert "Not a benchmark" in rep["honesty"]
    assert rep["curves"]["available"] is True
    assert "model_status" in proc.stdout

    # reproducibility: second run -> identical deterministic loss
    report2 = tmp_path / "report2.json"
    proc2 = _run_eval("--checkpoint", str(ckpt), "--data-dir", str(data),
                      "--report", str(report2), "--log", str(log),
                      "--split", "test", "--max-new-tokens", "16")
    assert proc2.returncode == 0
    rep2 = json.loads(report2.read_text(encoding="utf-8"))
    assert rep2["metrics"]["overall"]["loss"] == loss1
    assert (rep2["generation"]["samples"][0]["text"]
            == rep["generation"]["samples"][0]["text"])


def test_evaluate_partial_checkpoint_labelled(tmp_path: Path) -> None:
    torch.manual_seed(0)
    ckpt = tmp_path / "partial.pt"
    OQZHEVIModel(tiny_cfg()).save_checkpoint(
        ckpt, step=700, data_label="REAL_CORPUS datasets/processed/train.txt",
        train_loss=5.05)
    data = tmp_path / "data"
    data.mkdir()
    (data / "test.txt").write_text("hello world " * 60, encoding="utf-8")
    report = tmp_path / "r.json"
    proc = _run_eval("--checkpoint", str(ckpt), "--data-dir", str(data),
                     "--report", str(report), "--max-new-tokens", "8")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rep = json.loads(report.read_text(encoding="utf-8"))
    assert rep["model_status"] == "partially_trained"
