"""Phase 9: web application tests (FastAPI TestClient).

Honesty rules verified at the HTTP layer: no checkpoint → 503 with
``MODEL NOT TRAINED YET`` (never fabricated text), replies always carry
``model_status``/``step``/``seed`` + the experimental disclaimer, and
the page ships the permanent banner (roadmap requirement).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_CKPT = REPO_ROOT / "artifacts" / "smoke" / "smoke_checkpoint.pt"
client = TestClient(app)


def _ensure_smoke_ckpt(tmp_path: Path) -> None:
    """Build a REAL_CORPUS smoke checkpoint hermetically.

    CI has no ``datasets/processed`` corpus (honest refusal would exit 2),
    so we train the tiny smoke model on a small real-text fixture file in
    tmp — ``data_label`` stays ``REAL_CORPUS …`` → ``partially_trained``,
    exactly the status the assertions below require.
    """
    if SMOKE_CKPT.is_file():
        return
    corpus = tmp_path / "tiny_corpus.txt"
    if not corpus.is_file():
        line = ("OQZHEVI test corpus: বাংলাদেশ ও বিশ্ব সম্পর্কে ছোট ছোট "
                "বাক্য। The quick brown fox jumps over the lazy dog. ")
        corpus.write_text((line + "\n") * 400, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "train.py"),
         "--smoke", "--max-steps", "12",
         "--corpus", str(corpus),
         "--ckpt", str(SMOKE_CKPT)],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert SMOKE_CKPT.is_file()


def test_index_page_has_ui_and_disclaimer() -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    for token in ("OQZHEVI", "not a benchmark", "third-party",
                  "model_status", "ভাবছে"):   # loading state + bn UI
        assert token in r.text, token


def test_status_endpoint_reports_honestly(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OQZHEVI_CHECKPOINT", str(tmp_path / "none.pt"))
    s = client.get("/api/status").json()
    assert s["available"] is False
    assert "MODEL NOT TRAINED YET" in s["reason"]
    assert "third-party" in s["reason"]
    assert s["model_status"] == "not_a_trained_model"


def test_chat_refuses_without_checkpoint(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OQZHEVI_CHECKPOINT", str(tmp_path / "none.pt"))
    r = client.post("/api/chat", json={"prompt": "hi"})
    assert r.status_code == 503
    body = r.json()
    assert "MODEL NOT TRAINED YET" in body["error"]
    assert "third-party" in body["hint"]
    assert "text" not in body          # never fabricated output
    assert "generated" not in body


def test_chat_with_real_checkpoint(monkeypatch, tmp_path) -> None:
    _ensure_smoke_ckpt(tmp_path)
    monkeypatch.setenv("OQZHEVI_CHECKPOINT", str(SMOKE_CKPT))
    r = client.post("/api/chat",
                    json={"prompt": "hello", "seed": 7, "history": []})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["model_status"] == "partially_trained"
    assert b["step"] > 0          # hermetic CI build: 12, local default: 20
    assert b["seed"] == 7
    assert b["data_label"].startswith("REAL_CORPUS")
    assert "not a benchmark" in b["disclaimer"].lower()
    assert "third-party" in b["disclaimer"]
    assert isinstance(b["text"], str)


def test_chat_reproducible_and_seed_advances(monkeypatch, tmp_path) -> None:
    _ensure_smoke_ckpt(tmp_path)
    monkeypatch.setenv("OQZHEVI_CHECKPOINT", str(SMOKE_CKPT))
    base = {"prompt": "hello", "seed": 7}
    r1 = client.post("/api/chat", json={**base, "history": []}).json()
    r2 = client.post("/api/chat", json={**base, "history": []}).json()
    assert r1["text"] == r2["text"] and r1["seed"] == r2["seed"] == 7
    # a longer conversation uses a different (advanced) seed
    r3 = client.post("/api/chat", json={
        **base,
        "history": [{"role": "user", "text": "a"},
                    {"role": "assistant", "text": "b"}],
    }).json()
    assert r3["seed"] == 7 + 2
    assert r3["model_status"] == "partially_trained"


def test_engine_reloads_when_checkpoint_file_changes(monkeypatch,
                                                     tmp_path) -> None:
    """Cache key = (path, mtime, size): a replaced checkpoint on disk
    must be reloaded so chat metadata always matches /api/status."""
    import os

    import app.main as m

    _ensure_smoke_ckpt(tmp_path)
    monkeypatch.setenv("OQZHEVI_CHECKPOINT", str(SMOKE_CKPT))
    calls = {"n": 0}
    real = m.load_for_inference

    def spy(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(m, "load_for_inference", spy)
    monkeypatch.setattr(m, "_engine", None)
    monkeypatch.setattr(m, "_engine_key", None)

    body = {"prompt": "hi", "seed": 1, "history": []}
    assert client.post("/api/chat", json=body).status_code == 200
    assert calls["n"] == 1
    assert client.post("/api/chat", json=body).status_code == 200
    assert calls["n"] == 1                 # unchanged file → cache hit
    os.utime(SMOKE_CKPT)                   # file updated on disk
    assert client.post("/api/chat", json=body).status_code == 200
    assert calls["n"] == 2                 # reload → metadata matches file


def test_chat_rejects_empty_prompt(monkeypatch) -> None:
    monkeypatch.setenv("OQZHEVI_CHECKPOINT", str(SMOKE_CKPT))
    r = client.post("/api/chat", json={"prompt": ""})
    assert r.status_code == 422   # pydantic min_length — honest validation
