"""Tests for the Phase-3 tokenizer — CPU only, no network.

A small BPE is trained on a fixture corpus (fast). If the real trained
tokenizer (config/tokenizer.json) exists in the checkout, extra checks
run against it; otherwise they are skipped (CI never needs the corpus).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from oqzhevi.tokenizer import OqzheviTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
REAL_TOKENIZER = REPO_ROOT / "config" / "tokenizer.json"
REAL_REPORT = REPO_ROOT / "config" / "tokenizer_report.json"

FIXTURE_CORPUS = "\n".join(
    [
        "The morning light fell across the quiet village road and the river beyond it.",
        "বাংলা ভাষায় লেখা একটি বাক্য, যেটি পরীক্ষার জন্য তৈরি করা হয়েছে।",
        "A decoder-only transformer learns to predict the next token in a sequence.",
        "সাগরের জলে নৌকা ভেসে যেতে থাকল, আর মেঘ ক্রমশ ঘন হতে থাকল।",
        "Random initialization means the weights start from noise, not pretrained values.",
        "কবিতা ও গদ্য বাংলা সাহিত্যের প্রধান অংশ, এবং এটি ভাষার সম্পদ।",
        "Training on a tiny corpus proves only that the pipeline works end to end.",
        "নদীর ধারে গাছের নিচে শিশুরা খেলছিল এবং বৃদ্ধরা আড়াই দিচ্ছিলেন।",
        "Evaluation must separate randomly initialized models from trained ones.",
        "পৃথিবীতে প্রতিটি ভাষার নিজস্ব ইতিহাস ও সংস্কৃতি রয়েছে বলে আমরা জানি।",
    ]
    * 20  # enough lines for the BPE trainer to find merges
) + "\n"


@pytest.fixture(scope="module")
def fixture_tokenizer(tmp_path_factory: pytest.TempPathFactory) -> Path:
    import train_tokenizer

    tmp = tmp_path_factory.mktemp("toktest")
    corpus = tmp / "train.txt"
    corpus.write_text(FIXTURE_CORPUS, encoding="utf-8")
    rc = train_tokenizer.main([
        "--corpus", str(corpus),
        "--vocab-size", "400",
        "--out", str(tmp / "tokenizer.json"),
        "--report", str(tmp / "report.json"),
        "--no-update-manifest",
    ])
    assert rc == 0
    return tmp / "tokenizer.json"


def test_fixture_tokenizer_roundtrip(fixture_tokenizer: Path) -> None:
    tok = OqzheviTokenizer.from_file(fixture_tokenizer)
    # Requested 400 + at most 256 missing byte-alphabet tokens added for
    # lossless encoding (see train_tokenizer.py).
    assert 100 < tok.vocab_size <= 400 + 256
    assert tok.roundtrip_ok("বাংলা ভাষায় লেখা একটি বাক্য")
    assert tok.roundtrip_ok("The morning light fell across the road.")


def test_fixture_tokenizer_eos_token(fixture_tokenizer: Path) -> None:
    tok = OqzheviTokenizer.from_file(fixture_tokenizer)
    ids = tok.encode("hello world", add_eos=True)
    assert ids[-1] == tok.eos_id
    assert "<eos>" in tok.decode(ids, skip_special_tokens=False)


def test_fixture_tokenizer_save_load_identical(fixture_tokenizer: Path, tmp_path: Path) -> None:
    tok = OqzheviTokenizer.from_file(fixture_tokenizer)
    out = tmp_path / "copy.json"
    tok.save(out)
    tok2 = OqzheviTokenizer.from_file(out)
    text = "বাংলা ও English মিশ্র বাক্য।"
    assert tok.encode(text) == tok2.encode(text)


def test_missing_tokenizer_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="train_tokenizer"):
        OqzheviTokenizer.from_file(tmp_path / "nope.json")


# --------------------------------------------------------------------- #
# Optional: real trained artifacts (present after a local/Colab run)
# --------------------------------------------------------------------- #
@pytest.mark.skipif(not REAL_TOKENIZER.is_file(),
                    reason="real tokenizer not trained in this checkout")
def test_real_tokenizer_roundtrip() -> None:
    tok = OqzheviTokenizer.from_file(REAL_TOKENIZER)
    assert tok.vocab_size >= 1000
    samples = [
        "বাংলা ভাষা",
        "the transformer predicts the next token",
        "কপালকুণ্ডলা উপন্যাসের প্রথম পরিচ্ছেদ।",
    ]
    for s in samples:
        assert tok.roundtrip_ok(s), s


@pytest.mark.skipif(not REAL_REPORT.is_file(),
                    reason="real tokenizer report not present in this checkout")
def test_real_tokenizer_report_is_honest() -> None:
    report = json.loads(REAL_REPORT.read_text("utf-8"))
    assert report["roundtrip_lossless"] is True
    assert report["corpus_bytes"] > 0
    assert report["tokens_train_split"] > 0
    # initial alphabet (256 byte tokens) is reserved inside the budget
    assert report["initial_alphabet_bytes"] == 256
    assert report["vocab_size_actual"] <= report["vocab_size_requested"]
    assert report["roundtrip_per_split"]["train"] is True
