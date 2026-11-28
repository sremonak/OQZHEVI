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


def _ensure_smoke_ckpt() -> None:
    if not SMOKE_CKPT.is_file():
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "train.py"), "--smoke"],
            cwd=REPO_ROOT, check=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )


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


def test_chat_with_real_checkpoint(monkeypatch) -> None:
    _ensure_smoke_ckpt()
    monkeypatch.setenv("OQZHEVI_CHECKPOINT", str(SMOKE_CKPT))
    r = client.post("/api/chat",
                    json={"prompt": "hello", "seed": 7, "history": []})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["model_status"] == "partially_trained"
    assert b["step"] == 20
    assert b["seed"] == 7
    assert b["data_label"] == "REAL_CORPUS datasets/processed/train.txt"
    assert "not a benchmark" in b["disclaimer"].lower()
    assert "third-party" in b["disclaimer"]
    assert isinstance(b["text"], str)


def test_chat_reproducible_and_seed_advances(monkeypatch) -> None:
    _ensure_smoke_ckpt()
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


def test_chat_rejects_empty_prompt(monkeypatch) -> None:
    monkeypatch.setenv("OQZHEVI_CHECKPOINT", str(SMOKE_CKPT))
    r = client.post("/api/chat", json={"prompt": ""})
    assert r.status_code == 422   # pydantic min_length — honest validation
