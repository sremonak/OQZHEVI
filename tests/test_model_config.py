"""Tests for oqzhevi.model.config — Phase 1.

Validates loading, validation, serialization, and cross-checks of
config/model_config.json and config/training_config.json. CPU-only.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from oqzhevi.model.config import ModelConfig, TrainingConfig, load_configs

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_CFG = REPO_ROOT / "config" / "model_config.json"
TRAIN_CFG = REPO_ROOT / "config" / "training_config.json"


# --------------------------------------------------------------------- #
# Loading & validation of the shipped config files
# --------------------------------------------------------------------- #
def test_model_config_loads() -> None:
    cfg = ModelConfig.from_json(MODEL_CFG)
    assert cfg.model_type == "oqzhevi-gpt"
    assert cfg.n_layer > 0 and cfg.n_head > 0 and cfg.n_embd > 0
    assert cfg.n_embd % cfg.n_head == 0
    assert cfg.vocab_size > 0 and cfg.block_size > 0


def test_training_config_loads() -> None:
    cfg = TrainingConfig.from_json(TRAIN_CFG)
    assert cfg.run_name
    assert isinstance(cfg.seed, int)
    for section in TrainingConfig.REQUIRED_SECTIONS:
        assert isinstance(getattr(cfg, section), dict), f"section {section} must be an object"


def test_load_configs_cross_validation_passes() -> None:
    model_cfg, train_cfg = load_configs(MODEL_CFG, TRAIN_CFG)
    assert train_cfg.tokenizer["vocab_size"] == model_cfg.vocab_size
    assert train_cfg.batch["block_size"] == model_cfg.block_size


def test_shipped_configs_are_valid_json() -> None:
    for p in (MODEL_CFG, TRAIN_CFG):
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict)


# --------------------------------------------------------------------- #
# Validation errors must fail fast
# --------------------------------------------------------------------- #
def test_indivisible_head_dim_rejected() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(n_embd=250, n_head=4)


def test_nonpositive_dims_rejected() -> None:
    with pytest.raises(ValueError):
        ModelConfig(n_layer=0)
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=-1)


def test_bad_dropout_rejected() -> None:
    with pytest.raises(ValueError, match="dropout"):
        ModelConfig(dropout=1.5)


def test_vocab_mismatch_cross_check(tmp_path: Path) -> None:
    model_cfg = ModelConfig.from_json(MODEL_CFG)
    train_data = json.loads(TRAIN_CFG.read_text(encoding="utf-8"))
    train_data["tokenizer"]["vocab_size"] = model_cfg.vocab_size + 1
    bad_train = tmp_path / "train.json"
    bad_train.write_text(json.dumps(train_data), encoding="utf-8")
    with pytest.raises(ValueError, match="vocab_size"):
        load_configs(MODEL_CFG, bad_train)


def test_block_mismatch_cross_check(tmp_path: Path) -> None:
    train_data = json.loads(TRAIN_CFG.read_text(encoding="utf-8"))
    train_data["batch"]["block_size"] = 999
    bad_train = tmp_path / "train.json"
    bad_train.write_text(json.dumps(train_data), encoding="utf-8")
    with pytest.raises(ValueError, match="block_size"):
        load_configs(MODEL_CFG, bad_train)


def test_missing_config_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ModelConfig.from_json(tmp_path / "nope.json")


# --------------------------------------------------------------------- #
# Serialization round-trip
# --------------------------------------------------------------------- #
def test_model_config_round_trip(tmp_path: Path) -> None:
    cfg = ModelConfig.from_json(MODEL_CFG)
    out = tmp_path / "model_config.json"
    cfg.save_json(out)
    cfg2 = ModelConfig.from_json(out)
    assert cfg.to_dict() == cfg2.to_dict()


def test_training_config_round_trip(tmp_path: Path) -> None:
    cfg = TrainingConfig.from_json(TRAIN_CFG)
    out = tmp_path / "training_config.json"
    cfg.save_json(out)
    cfg2 = TrainingConfig.from_json(out)
    assert cfg.to_dict() == cfg2.to_dict()


# --------------------------------------------------------------------- #
# Parameter estimation sanity
# --------------------------------------------------------------------- #
def test_param_estimate_is_sane() -> None:
    cfg = ModelConfig.from_json(MODEL_CFG)
    est = cfg.estimate_num_params()["total_estimated"]
    # The shipped tiny prototype should be single-digit millions, not zero/billions.
    assert 1_000_000 < est < 100_000_000
    # Tied head must not double-count embeddings.
    assert cfg.estimate_num_params()["output_head"] == 0


def test_head_dim_property() -> None:
    cfg = ModelConfig.from_json(MODEL_CFG)
    assert cfg.head_dim * cfg.n_head == cfg.n_embd
