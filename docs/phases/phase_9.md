# Phase 9 — Web application (responsive chat UI)

**Status: ✅ delivered (FastAPI app + tests + deploy guide); owner-side
deploy (temporary Colab link or free HF Space) is a copy-paste choice.**

## Goal (roadmap row 9)

"Responsive UI, chat history, Bengali/English, loading/error states,
experimental-model disclaimer" — a phone-friendly chat page backed by
**this project's own inference engine**, carrying every Phase-8 honesty
rule into HTTP.

## What was built

### `app/main.py` (FastAPI)
- **`GET /`** — single-file responsive UI:
  - Bengali/English chat page (works in a phone browser, `viewport`
    meta, wide/narrow layouts),
  - chat bubbles + **session history** (client keeps the transcript and
    sends it back so seeds advance per turn, exactly like the CLI's
    `--interactive`),
  - **loading state** ("⏳ ভাবছে…") and **error states** (network
    errors, server errors, honest 503s shown as red bubbles),
  - permanent **experimental disclaimer banner** + per-message
    `model_status · step · seed · experimental — not a benchmark`
    metadata line under every reply,
  - live `/api/status` line (model ready / honest reason).
- **`GET /api/status`** — the Phase-8 `inference_status` probe over
  HTTP (`available`, `reason`, `model_status`, `step`, …).
- **`POST /api/chat`** `{prompt, seed, history}` →
  `complete()` from `oqzhevi.inference` (project-only, qa framing):
  - **no checkpoint → HTTP 503** with `MODEL NOT TRAINED YET`, the
    `model_status`, and `"No third-party model will be used as a
    fallback"` — no text field at all (never fabricated output);
  - success → `{text, model_status, step, seed, data_label, parameters,
    checkpoint, disclaimer}`.
- Checkpoint path via `OQZHEVI_CHECKPOINT` env (Colab/Drive/Space
  friendly); engine cached per path.

### Honesty parity (Phase 8 → web)
| Rule | CLI (Phase 8) | Web (Phase 9) |
|---|---|---|
| no checkpoint | exit 1 `MODEL NOT TRAINED YET` | HTTP 503 same wording |
| third-party fallback | refused, message shown | refused, `hint` field |
| metadata before output | header printed first | status line + per-message meta |
| not-a-benchmark | footer label | banner + meta + `disclaimer` field |

### Deploy (`docs/DEPLOY_BN.md`, Bengali, one cell per step)
1. **Temporary, zero-signup:** Colab cell → uvicorn + free Cloudflare
   `trycloudflare.com` tunnel → phone URL (dies when the runtime ends).
2. **Permanent, free:** Hugging Face Spaces (free account) — same app,
   `OQZHEVI_CHECKPOINT` points at the uploaded checkpoint (≈21 MB).

## Tests (`tests/test_app.py`, 6 tests)
Page ships UI + disclaimer + bn strings; status endpoint honest;
chat refuses without checkpoint (503, no `text` key); chat with the
real smoke checkpoint returns `partially_trained`/step 20/seed/metadata;
same prompt+seed → identical text, history length advances the seed;
empty prompt → 422 validation.

**Suite: 237 passed** (CI re-verifies).

## Known limitations (honest)
- Server holds ONE checkpoint in memory (per path) — fine for a
  personal demo, not multi-tenant.
- Free temporary links die with the runtime; permanent hosting needs
  the owner's free HF account (documented, optional).
- Generation quality = the Phase-8 model's quality (small, own-corpus,
  often incoherent — labelled everywhere).

## What remains
Phase 10: final documentation & release (tagged release, artifacts
policy, honest limitations report).
