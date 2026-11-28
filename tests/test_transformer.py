"""Unit tests for the OQZHEVI Transformer (Phase 2) — CPU only.

Covers: forward shapes, causality, parameter accounting, random init,
gradient flow, overfitting a tiny batch (proof the model can learn),
generation (temperature/top-k), and checkpoint round-trip.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from oqzhevi.model.config import ModelConfig
from oqzhevi.model.transformer import Block, FeedForward, OQZHEVIModel, build_model

REPO_ROOT = Path(__file__).resolve().parents[1]


def tiny_config(**overrides) -> ModelConfig:
    """Small config so every test finishes in well under a second on CPU."""
    base = dict(
        vocab_size=128,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=64,
        dropout=0.0,  # deterministic tests
        bias=False,
        tie_word_embeddings=True,
    )
    base.update(overrides)
    return ModelConfig(**base)


def shipped_config() -> ModelConfig:
    return ModelConfig.from_json(REPO_ROOT / "config" / "model_config.json")


# --------------------------------------------------------------------- #
# Shapes & forward pass
# --------------------------------------------------------------------- #
def test_forward_shapes_tiny() -> None:
    torch.manual_seed(0)
    cfg = tiny_config()
    model = OQZHEVIModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (3, 16))
    logits, loss = model(idx)
    assert logits.shape == (3, 16, cfg.vocab_size)
    assert loss is None


def test_forward_shapes_with_targets_and_finite_loss() -> None:
    torch.manual_seed(0)
    cfg = tiny_config()
    model = OQZHEVIModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (4, 16))
    targets = torch.randint(0, cfg.vocab_size, (4, 16))
    logits, loss = model(idx, targets)
    assert logits.shape == (4, 16, cfg.vocab_size)
    assert loss is not None and loss.ndim == 0
    assert torch.isfinite(loss)
    # Untrained model should be near uniform: loss ~ ln(vocab)
    assert 2.0 < loss.item() < math.log(cfg.vocab_size) + 1.0


def test_forward_on_shipped_config() -> None:
    torch.manual_seed(0)
    cfg = shipped_config()
    model = OQZHEVIModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (1, 8))
    targets = torch.randint(0, cfg.vocab_size, (1, 8))
    logits, loss = model(idx, targets)
    assert logits.shape == (1, 8, cfg.vocab_size)
    assert torch.isfinite(loss)


def test_sequence_longer_than_block_size_rejected() -> None:
    cfg = tiny_config(block_size=16)
    model = OQZHEVIModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (1, 17))
    with pytest.raises(ValueError, match="block_size"):
        model(idx)


def test_target_shape_mismatch_rejected() -> None:
    cfg = tiny_config()
    model = OQZHEVIModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    bad_targets = torch.randint(0, cfg.vocab_size, (2, 7))
    with pytest.raises(ValueError, match="shape"):
        model(idx, bad_targets)


# --------------------------------------------------------------------- #
# Causality — the defining property of a decoder-only LM
# --------------------------------------------------------------------- #
def test_causality_outputs_unchanged_by_future_tokens() -> None:
    torch.manual_seed(0)
    cfg = tiny_config()
    model = OQZHEVIModel(cfg).eval()

    x1 = torch.randint(0, cfg.vocab_size, (2, 16))
    x2 = x1.clone()
    x2[:, 12:] = torch.randint(0, cfg.vocab_size, (2, 4))  # change the future

    logits1, _ = model(x1)
    logits2, _ = model(x2)

    # Positions 0..11 must be identical (they cannot see positions 12..15)
    assert torch.allclose(logits1[:, :12], logits2[:, :12], atol=1e-5)
    # Sanity: the model does use the changed tokens somewhere
    assert not torch.allclose(logits1[:, 12:], logits2[:, 12:], atol=1e-5)


def test_attention_module_causality() -> None:
    """Direct test on the attention layer: past outputs unaffected by future input."""
    torch.manual_seed(0)
    cfg = tiny_config()
    attn = Block(cfg).attn.eval()
    x1 = torch.randn(1, 12, cfg.n_embd)
    x2 = x1.clone()
    x2[:, 8:] = torch.randn(1, 4, cfg.n_embd)
    y1 = attn(x1)
    y2 = attn(x2)
    assert torch.allclose(y1[:, :8], y2[:, :8], atol=1e-5)


# --------------------------------------------------------------------- #
# Initialization & parameter accounting
# --------------------------------------------------------------------- #
def test_parameter_count_matches_estimate() -> None:
    """The config-based estimate must match the real model exactly (bias=False, tied head)."""
    for cfg in (tiny_config(), tiny_config(tie_word_embeddings=False), shipped_config()):
        model = OQZHEVIModel(cfg)
        actual = sum(p.numel() for p in model.parameters())
        estimated = cfg.estimate_num_params()["total_estimated"]
        assert actual == estimated, f"{cfg}: actual {actual} != estimated {estimated}"


def test_weights_are_random_and_differ_across_seeds() -> None:
    torch.manual_seed(0)
    m1 = OQZHEVIModel(tiny_config())
    torch.manual_seed(1)
    m2 = OQZHEVIModel(tiny_config())
    p1 = torch.cat([p.flatten() for p in m1.parameters()])
    p2 = torch.cat([p.flatten() for p in m2.parameters()])
    assert not torch.equal(p1, p2), "different seeds must give different random weights"
    # Not degenerate: not all zeros; random-init matrices sit near std=0.02.
    # (LayerNorm weights are excluded: they are initialized to 1, not 0.)
    assert p1.abs().sum() > 0
    matrix_stds = [
        p.std().item() for p in m1.parameters() if p.ndim >= 2
    ]
    assert matrix_stds, "model should have matrix parameters"
    assert all(0.005 < s < 0.05 for s in matrix_stds), matrix_stds


def test_no_pretrained_files_referenced() -> None:
    """Source code must never mention pretrained weight downloads."""
    model_dir = REPO_ROOT / "oqzhevi" / "model"
    for py in model_dir.glob("*.py"):
        text = py.read_text(encoding="utf-8").lower()
        for banned in ("from_pretrained", "huggingface", "hf_hub", "download("):
            assert banned not in text, f"{py.name} must not reference '{banned}'"


def test_weight_tying() -> None:
    cfg = tiny_config(tie_word_embeddings=True)
    model = OQZHEVIModel(cfg)
    assert model.lm_head.weight is model.transformer.embeddings.token.emb.weight

    cfg2 = tiny_config(tie_word_embeddings=False)
    model2 = OQZHEVIModel(cfg2)
    assert model2.lm_head.weight is not model2.transformer.embeddings.token.emb.weight


# --------------------------------------------------------------------- #
# Gradients & learning (proof the architecture can actually train)
# --------------------------------------------------------------------- #
def test_gradients_flow_to_all_parameters() -> None:
    torch.manual_seed(0)
    cfg = tiny_config()
    model = OQZHEVIModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    targets = torch.randint(0, cfg.vocab_size, (2, 16))
    _, loss = model(idx, targets)
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"no gradient reached {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite gradient in {name}"


def test_overfits_a_tiny_batch() -> None:
    """The model must be able to memorize one small batch — the minimum
    proof that the architecture + loss + optimizer wiring can learn.
    This is a CPU smoke test, NOT a claim about real training."""
    torch.manual_seed(0)
    cfg = tiny_config()
    model = OQZHEVIModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (8, 32))
    targets = torch.roll(idx, shifts=-1, dims=1)  # next-token task

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    first_loss, last_loss = None, None
    for step in range(150):
        _, loss = model(idx, targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if first_loss is None:
            first_loss = loss.item()
        last_loss = loss.item()
        if step % 50 == 0:
            assert math.isfinite(loss.item()), f"non-finite loss at step {step}"

    assert last_loss is not None
    assert last_loss < first_loss * 0.5, (
        f"loss did not decrease enough: {first_loss:.3f} -> {last_loss:.3f}"
    )
    assert last_loss < 2.0, f"memorization loss too high: {last_loss:.3f}"


# --------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------- #
def test_generate_shapes_and_token_range() -> None:
    torch.manual_seed(0)
    cfg = tiny_config()
    model = OQZHEVIModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 5))
    out = model.generate(idx, max_new_tokens=10, temperature=1.0, top_k=20)
    assert out.shape == (2, 15)
    assert out.min() >= 0 and out.max() < cfg.vocab_size
    # prompt must be preserved verbatim
    assert torch.equal(out[:, :5], idx)


def test_generate_greedy_is_deterministic() -> None:
    cfg = tiny_config()
    model = OQZHEVIModel(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 4))
    a = model.generate(idx, max_new_tokens=8, temperature=0.0)
    b = model.generate(idx, max_new_tokens=8, temperature=0.0)
    assert torch.equal(a, b)


def test_generate_seeded_sampling_is_reproducible() -> None:
    cfg = tiny_config()
    model = OQZHEVIModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (1, 4))
    torch.manual_seed(123)
    a = model.generate(idx, max_new_tokens=8, temperature=1.0, top_k=10)
    torch.manual_seed(123)
    b = model.generate(idx, max_new_tokens=8, temperature=1.0, top_k=10)
    assert torch.equal(a, b)


def test_generate_rejects_bad_arguments() -> None:
    cfg = tiny_config()
    model = OQZHEVIModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (1, 4))
    with pytest.raises(ValueError):
        model.generate(idx, max_new_tokens=-1)
    with pytest.raises(ValueError):
        model.generate(idx, max_new_tokens=5, top_k=0)


def test_top_k_one_is_greedy() -> None:
    cfg = tiny_config()
    model = OQZHEVIModel(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 4))
    a = model.generate(idx, max_new_tokens=6, temperature=1.0, top_k=1)
    b = model.generate(idx, max_new_tokens=6, temperature=0.0)
    assert torch.equal(a, b)


# --------------------------------------------------------------------- #
# Checkpoint round-trip
# --------------------------------------------------------------------- #
def test_checkpoint_round_trip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = tiny_config()
    model = OQZHEVIModel(cfg)
    model.eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 8))

    ckpt = tmp_path / "model.pt"
    model.save_checkpoint(ckpt, step=0, note="phase2-test")

    loaded, loaded_cfg, payload = OQZHEVIModel.load_checkpoint(ckpt)
    loaded.eval()
    assert loaded_cfg.to_dict() == cfg.to_dict()
    assert payload["metadata"]["step"] == 0

    logits1, _ = model(idx)
    logits2, _ = loaded(idx)
    assert torch.allclose(logits1, logits2, atol=1e-6), "loaded model must behave identically"


def test_checkpoint_rejects_foreign_files(tmp_path: Path) -> None:
    ckpt = tmp_path / "foreign.pt"
    torch.save({"some": "random", "state": torch.zeros(3)}, ckpt)
    with pytest.raises(ValueError, match="not an OQZHEVI checkpoint"):
        OQZHEVIModel.load_checkpoint(ckpt)


# --------------------------------------------------------------------- #
# Factory & submodules
# --------------------------------------------------------------------- #
def test_build_model_factory() -> None:
    model = build_model(tiny_config())
    assert isinstance(model, OQZHEVIModel)


def test_feedforward_and_block_shapes() -> None:
    cfg = tiny_config()
    x = torch.randn(2, 10, cfg.n_embd)
    assert FeedForward(cfg)(x).shape == x.shape
    assert Block(cfg)(x).shape == x.shape
