# CLAUDE.md — bix-ai

FastAPI chat router at `ai.bix.computer` (compose service `ai-router`, port 3005):
one chat UI in front of local Ollama, Claude (`api` per-token, `pro` via the `claude`
CLI on the subscription) and OpenRouter (personal key, server-side spend caps).

## Direction

- **ai.Bix is becoming the workbench** (agreed 2026-11-18, plan in `PLAN-workbench.md`):
  the primary interface for development on bix, replacing the terminal — every Claude
  Code task in a list with goal, progress, what it's blocked on, screenshots/videos, and
  **Open** to continue the session. Sessions run as matt on Pro; other models are
  secondary. Judge new work against it. The current chat UI (mauve accent, own CSS
  variables) predates the suite design system; the workbench follows the suite system.
- **Removed in the 2026-10 overhaul (`PLAN-overhaul.md`) — don't reintroduce:**
  self-modification/staging/deploy machinery, Steam, log tools, `auto` mode routing,
  conversation compaction, and every background per-turn model call.

## Where to start

- `streaming/loop.py` `run_tool_loop` is the one governed agentic loop (api/local/
  openrouter); `streaming/pro.py` drives the `claude` CLI over MCP (`bix_mcp.py`).
- `tools.py` `TOOL_TABLE` defines each tool once; Anthropic/Ollama/MCP shapes derive
  from it. Add a tool = one table entry.
- System prompt = `identity.py` (immutable core, always prepended so editing can't
  delete the ground rules) + `prompt_store.py` (editable `data/prompt/custom.md`, a bind
  mount: no rebuild needed). Model-facing docs are `docs/*.md`.

## How to run

```bash
# Tests (canonical: the Docker test stage, not the local .venv, which drifts from pinned deps)
docker build --target test /home/matt/apps/bix-ai

# Production (from bix-infra/)
docker compose build ai-router && docker compose up -d ai-router
docker logs apps-ai-router-1 -f

# Dev outside Docker
export OLLAMA_HOST=http://localhost:11434
export SUMMARY_LOCAL_MODEL=gemma4:26b
pip install -r requirements.txt pytest
uvicorn main:app --reload --port 8000
```

- The Docker build is a hard test gate: `runtime` depends on `test` via `COPY --from`,
  so a failing suite fails the deploy.
- Every change needs a rebuild: the app, including `static/index.html`, is `COPY`-ed in.
- The suite is fully offline (all httpx clients and `ollama_chat` callables faked).
- `GIT_SHA`/`BUILT_AT` ARGs sit at the end of the runtime stage on purpose; moving them
  earlier busts the pip/test layer cache every build.

## Secrets and host setup (outside the repo)

- Keys live in `bix-infra/.env`: `BIX_AI_API_KEY` → `ANTHROPIC_API_KEY`,
  `BIX_AI_OPENROUTER_KEY` → `OPENROUTER_API_KEY` (mapped in the compose file). There is
  no `.env` in `bix-ai/`. Check presence without printing:
  `docker exec apps-ai-router-1 sh -c 'test -n "$ANTHROPIC_API_KEY" && echo set || echo missing'`.
  Without the OpenRouter key, `mode=openrouter` returns 503.
- OpenRouter's daily spend is summed from `routing.ndjson`; deleting the log resets the cap.
- **Ollama** (host systemd, `/etc/systemd/system/ollama.service.d/override.conf`) must
  set `OLLAMA_HOST=0.0.0.0` so the container can reach it. That is Ollama's bind
  address, not this repo's `config.OLLAMA_HOST` client knob (same name, opposite side).
- **AMD RX 6600M (gfx1032) runs Ollama on Vulkan, not ROCm.** rocBLAS ships no gfx1032
  kernels; the old `HSA_OVERRIDE_GFX_VERSION=10.3.0` spoof hangs the ROCm probe for 30 s
  since Ollama 0.21 and falls back to CPU. The override needs `OLLAMA_VULKAN=1` and
  `OLLAMA_LLM_LIBRARY=vulkan`; do NOT set `HSA_OVERRIDE_GFX_VERSION` or any
  `*_VISIBLE_DEVICES`. Regression: `/api/ps` shows `size_vram: 0`, or `journalctl -u
  ollama` shows `failure during GPU discovery` / `library=cpu`. Healthy:
  `inference compute id=gpu0 library=vulkan`.
- **`gemma4:e2b` is deleted from the host**, but `config.py` still defaults
  `SUMMARY_LOCAL_MODEL` to it, so the pre-pass classify fallback silently fails open
  unless overridden. Compose sets `gemma4:26b`; export it for dev runs.
- Ollama unloads models after ~5 min idle; the sidebar's GPU "idle" is expected.

## Invariants and gotchas

- **One write path.** Outside its own `DATA_DIR` and `logs/`, bix-ai writes only via
  `workspace.py`: todo suggestions into the jobs inbox (`TODOS_INBOX`) and drafts into
  `bix-infra/outbox/`. Todos are read from the jobs export (`TODOS_EXPORT`); the file
  shapes are the jobs contract, and jobs rejects anything else. A complete is a
  suggestion Matt confirms, never a state change. Never add a tool or route that writes
  elsewhere, nor a general host write tool; entries stay capped and tagged `ai.Bix (<actor>)`.
  Agent mode's `write_file`/`edit_file` only reach the sandboxed runner's clones under
  `/srv/bixagent`. Never weaken `fs_core.is_denied_path`.
- **Model-attribution tags are never stored.** `convstate.tag_messages` prefixes sent
  assistant turns with `[router-model <name>]` so a second model sees whose answer is
  whose instead of agreeing with "itself"; `strip_tags` must undo it exactly before the
  `history` tail is folded back, or tags compound. The `turns` sidecar sits beside
  `messages`, never as a key on one: messages go to providers, where unknown keys 400.
- **The pre-pass (`strategy.py`) never paraphrases.** Ollama only classifies/ranks;
  code slices excerpts verbatim and spills originals to the blob store. Keep it free of
  `main.py` imports so it stays unit-testable. If it raises, forward the original body.
- **Model output is untrusted HTML.** Always sanitise through DOMPurify in `renderMd`;
  marked/DOMPurify/KaTeX are pinned in `static/vendor/` (no CDN), and `main.py`'s CSP
  keeps rendered text from leaking via remote URLs.
- **SSE contract:** `tests/fixtures/sse/*.json` pin the exact event sequences, and
  `static/index.html` handles every event. A failing `test_sse_fixtures.py` is usually a
  bug; regenerate (`RECORD_SSE=1 pytest tests/test_sse_fixtures.py`) only for an
  intended change, and update the UI to match. Don't add fields to `metrics`.
- Long streams (Ollama pulls) must stay wrapped in `with_keepalive`, or Cloudflare kills
  them at ~100 s idle.
- Approvals are in-process futures: the app needs a single uvicorn worker.
- `config.FS_ROOT`/`DATA_DIR`/`CONVERSATIONS_DIR` are read at call time so tests can
  monkeypatch them; keep that.
- Prompt-editor POSTs need `access.allowed`, so a dev run without `ACCESS_AUD` can't
  save from the page; edit `data/prompt/custom.md` directly.
- A limit breach or upstream failure degrades the turn, never the stream, and never
  ends in a clean `done`. Governor caps are runaway backstops; the `budget` event makes
  them visible before they bite.
- Outbound HTTP is `httpx.AsyncClient` only; keep handlers async with no blocking I/O.
  Ollama's host comes only from `config.OLLAMA_HOST`/`OLLAMA_URL`.
