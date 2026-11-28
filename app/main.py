"""Phase 9 — OQZHEVI web application (FastAPI).

A responsive Bengali/English chat UI backed by THIS project's own
inference engine (``oqzhevi.inference``). Honesty rules are inherited
and enforced here too:

- no checkpoint → HTTP 503 with ``MODEL NOT TRAINED YET`` and the
  "no third-party fallback" reason — never fake text;
- every reply carries ``model_status``, ``step`` and ``seed`` metadata
  plus the experimental/not-a-benchmark disclaimer;
- the page itself shows the disclaimer permanently (roadmap: "chat
  history, Bengali/English, loading/error states, experimental-model
  disclaimer").

Run locally:  OQZHEVI_CHECKPOINT=artifacts/smoke/smoke_checkpoint.pt \\
               uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from oqzhevi.inference import (
    complete,
    inference_status,
    load_for_inference,
)

DISCLAIMER = (
    "Experimental model trained on this project's own corpus only; "
    "continuations can be incoherent. Not a benchmark, not a commercial "
    "assistant, and NO third-party pretrained model is involved."
)

app = FastAPI(title="OQZHEVI Web Chat", version="0.9.0")


def _checkpoint_path() -> str:
    """Checkpoint path — env-overridable so Colab/Spaces can point at
    Drive or the bundled artifacts without code changes."""
    return os.environ.get(
        "OQZHEVI_CHECKPOINT", "artifacts/checkpoints/checkpoint_latest.pt"
    )


_engine = None
_engine_key: tuple | None = None


def _file_key(path: str) -> tuple:
    """(path, mtime_ns, size) — changes when the checkpoint file on disk
    changes, so cached metadata can never disagree with /api/status."""
    try:
        st = Path(path).stat()
        return (path, st.st_mtime_ns, st.st_size)
    except OSError:
        return (path, 0, 0)


def _get_engine():
    """Cached engine loader — returns (engine | None, status dict).

    The cache key includes the file's mtime/size: if the checkpoint on
    disk is replaced (e.g. a new training run), the next request reloads
    instead of serving stale weights with mismatched metadata.
    """
    global _engine, _engine_key
    st = inference_status(_checkpoint_path())
    if not st["available"]:
        return None, st
    key = _file_key(st["checkpoint"])
    if _engine is None or _engine_key != key:
        # qa framing matches the Phase-8 CLI default (--template qa)
        _engine = load_for_inference(st["checkpoint"], prompt_style="qa")
        _engine_key = key
    return _engine, st


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    seed: int = 42
    history: list[dict[str, str]] = Field(default_factory=list)


# ---------------------------------------------------------------- API


@app.get("/api/status")
def status() -> dict[str, Any]:
    return inference_status(_checkpoint_path())


@app.post("/api/chat")
def chat(req: ChatRequest):
    engine, st = _get_engine()
    if engine is None:
        # Honest refusal — identical wording to the CLI (Phase 8).
        return JSONResponse(
            status_code=503,
            content={
                "error": st["reason"],
                "model_status": st.get("model_status", "not_a_trained_model"),
                "hint": "No third-party model will be used as a fallback.",
            },
        )
    # Seed advances with conversation length (same idea as the CLI's
    # --interactive): reproducible per turn, varied across turns.
    turn = len(req.history)
    out = complete(
        engine,
        req.prompt,
        max_new_tokens=120,
        temperature=0.8,
        top_k=40,
        seed=req.seed + turn,
    )
    hdr = engine.header
    return {
        "text": out["text"],
        "model_status": out["model_status"],
        "step": out["step"],
        "seed": out["seed"],
        "data_label": hdr["data_label"],
        "parameters": hdr["model_parameters"],
        "checkpoint": engine.checkpoint.name,
        "disclaimer": DISCLAIMER,
    }


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return PAGE


# ---------------------------------------------------------------- UI

PAGE = """<!doctype html>
<html lang="bn">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OQZHEVI চ্যাট — প্রায়োগিক মডেল</title>
<style>
  :root { --bg:#0f1220; --panel:#171b2f; --me:#2d5bd7; --bot:#242a45;
          --txt:#eef1ff; --dim:#9aa3c7; --warn:#ffb454; --err:#ff6b6b; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, "Noto Sans Bengali", sans-serif;
         background: var(--bg); color: var(--txt); }
  header { padding: 12px 16px; background: var(--panel);
           border-bottom: 1px solid #2a3154; }
  header h1 { margin:0; font-size: 18px; }
  header .sub { color: var(--dim); font-size: 12px; margin-top: 2px; }
  #banner { background:#3a2d10; color: var(--warn); font-size: 13px;
            padding: 8px 16px; border-bottom: 1px solid #5a4520; }
  #status { font-size: 12px; color: var(--dim); padding: 6px 16px; }
  #chat { padding: 12px; max-width: 780px; margin: 0 auto;
          display: flex; flex-direction: column; gap: 10px;
          min-height: 45vh; }
  .msg { padding: 10px 14px; border-radius: 12px; max-width: 88%;
         white-space: pre-wrap; word-break: break-word; line-height: 1.45; }
  .me  { align-self: flex-end; background: var(--me); }
  .bot { align-self: flex-start; background: var(--bot); }
  .meta { display:block; font-size: 11px; color: var(--dim); margin-top:6px; }
  .err { background:#3a1520; color:#ff9d9d; align-self: stretch; }
  form { display:flex; gap:8px; padding: 12px; max-width: 780px;
         margin: 0 auto; position: sticky; bottom: 0; background: var(--bg); }
  input[type=text] { flex:1; padding: 12px; border-radius: 10px;
         border:1px solid #2a3154; background: var(--panel); color:var(--txt);
         font-size: 16px; }
  button { padding: 12px 18px; border-radius: 10px; border:0;
         background: var(--me); color:#fff; font-size: 15px; font-weight:600; }
  button:disabled { opacity:.5; }
  #spin { display:none; color: var(--dim); font-size:13px;
          padding: 0 16px 8px; max-width:780px; margin:0 auto; }
  footer { text-align:center; font-size:11px; color:var(--dim);
           padding: 14px; }
  @media (max-width: 480px) { .msg { max-width: 95%; } }
</style>
</head>
<body>
<header>
  <h1>🤖 OQZHEVI চ্যাট</h1>
  <div class="sub">ছোট মডেল · এই প্রজেক্টের নিজের কর্পাসে প্রশিক্ষিত ·
    EN/BN prompts welcome</div>
</header>
<div id="banner">⚠️ প্রায়োগিক পরীক্ষামূলক আউটপুট — continuation এলোমেলো হতে
 পারে। <b>Not a benchmark</b>, not a commercial assistant, কোনো
 third-party pretrained মডেল নয়।</div>
<div id="status">checking model…</div>
<div id="spin">⏳ ভাবছে… (loading)</div>
<div id="chat"></div>
<form id="f">
  <input id="p" type="text" placeholder="ইংরেজি বা বাংলায় লিখুন… / type in EN or BN…"
         autocomplete="off" maxlength="4000" required>
  <button id="send" type="submit">পাঠান ▶</button>
</form>
<footer id="foot">model_status: …</footer>
<script>
const chat = document.getElementById('chat');
let history = [];
let seed = 42;

function add(cls, text, meta) {
  const d = document.createElement('div');
  d.className = 'msg ' + cls;
  d.textContent = text;
  if (meta) { const m = document.createElement('span');
              m.className='meta'; m.textContent = meta; d.appendChild(m); }
  chat.appendChild(d); d.scrollIntoView({behavior:'smooth'});
  return d;
}

async function refreshStatus() {
  try {
    const r = await fetch('/api/status'); const s = await r.json();
    document.getElementById('status').textContent =
      (s.available ? '✅ model ready' : '❌ ' + s.reason) +
      ' · model_status: ' + s.model_status +
      (s.step != null ? ' · step ' + s.step : '');
  } catch (e) { document.getElementById('status').textContent =
      '❌ status check failed: ' + e; }
}
refreshStatus();

document.getElementById('f').addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const input = document.getElementById('p');
  const text = input.value.trim(); if (!text) return;
  input.value = '';
  add('me', text);
  const btn = document.getElementById('send'); btn.disabled = true;
  document.getElementById('spin').style.display = 'block';
  try {
    const r = await fetch('/api/chat', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({prompt:text, seed:seed, history:history})
    });
    const s = await r.json();
    if (!r.ok) {
      add('err', '❌ ' + (s.error || r.status) +
          (s.hint ? '\\n' + s.hint : ''));
    } else {
      history.push({role:'user', text:text});
      history.push({role:'assistant', text:s.text});
      add('bot', s.text,
          'model_status=' + s.model_status + ' · step=' + s.step +
          ' · seed=' + s.seed + ' · experimental — not a benchmark');
      document.getElementById('foot').textContent =
        'last reply: model_status=' + s.model_status +
        ' · step=' + s.step + ' · checkpoint=' + s.checkpoint;
    }
  } catch (e) { add('err', '❌ network error: ' + e); }
  document.getElementById('spin').style.display = 'none';
  btn.disabled = false; input.focus();
});
</script>
</body>
</html>
"""
