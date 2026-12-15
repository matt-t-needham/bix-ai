# CLAUDE.md — bix-ai

ai.Bix at `ai.bix.computer` (compose service `ai-router`, port 3005): a chat that works
like a commented document. One main thread, with side threads, notes and bookmarks
anchored to the exact text they came from. Models: local Ollama (the default), Claude
`pro` (the `claude` CLI on the subscription), Claude `api` (per-token) and OpenRouter
(personal key, server-side spend caps).

## Direction

- The rebuild plan is `bix-infra/plans/bix-ai/2026-12-10-doc-chat-rebuild.md`. Phase 1
  (core) is this backend plus the `frontend/` app (Vite + React + TS, phase 1b). Later
  phases add question lists, compaction and zoom-out, and richer editing. Judge new work
  against that plan.
- Compaction and background per-turn model calls are allowed again (plan, phase 3).
- Out of scope: agent/file tools, memory, multi-user. The old app (agent mode, approvals,
  todo/outbox tools, prompt editor, `/v1/messages` proxy) is in git history only.

## Where to start

- `docs/api.md` is the HTTP/SSE contract the frontend codes against. Change it first,
  then the code.
- `context.py` is the heart: what the model sees on a main-thread turn, a thread turn and
  a fold summary. It only reads rows; `tests/test_context.py` pins its rules.
- `db.py`: schema and every query (SQLite, `DATA_DIR/bix-ai.db`).
- `turns.py`: runs a turn (context → provider → SSE), stores the reply, writes the
  `spend` row and the `turn` log line.
- `streaming/events.py`: the provider interface and typed events. `providers.py` (Claude
  API, Ollama/OpenRouter with forge guardrails), `pro.py` (`claude -p`), `loop.py` (the
  tool loop). `models.py` picks the provider and checks a (mode, model) choice.
- `apptools.py`: app tools, defined once (none in phase 1). Pro reaches them through
  `bix_mcp.py`, an MCP forwarder to `/internal/mcp/*` with a per-run token.
- `main.py`: routes; serves `frontend/dist` when it exists.
- `evals/`: on-demand evals for the coming agents feature (`evals/README.md`). They use the
  Claude subscription; never run them from the Docker build or the test suite.

## How to run

```bash
# Tests (canonical: the Docker test stage, not the local .venv)
docker build --target test /home/matt/apps/bix-ai

# Production (from bix-infra/)
docker compose build ai-router && docker compose up -d ai-router
docker logs apps-ai-router-1 -f

# Dev outside Docker (mutating routes need an Access JWT; for a local run, patch
# access.allowed in-process rather than adding a bypass setting)
DATA_DIR=/tmp/bixai/data OLLAMA_HOST=http://localhost:11434 \
  python -c "import access, uvicorn; access.allowed = lambda r: True; import main; uvicorn.run(main.app, port=8765)"

# Frontend (no node on the host: run npm in a container, as UID 1000)
docker run --rm -u 1000:1000 -e HOME=/tmp -v "$PWD/frontend:/w" -w /w node:22-alpine \
  sh -c "npm ci && npm run typecheck && npm test && npm run build"   # → frontend/dist
```

- The Docker build is a hard test gate: `runtime` depends on `test` via `COPY --from`,
  and `test` depends on the `frontend` stage (typecheck, vitest, build).
- Frontend map: `src/anchors/sourcemap.ts` (rendered text ↔ markdown-source offsets,
  the part anchors depend on; its tests pin the rules), `anchors/dom.ts` (DOM selection
  → source range), `Markdown.tsx` (renders the map, no raw HTML), `App.tsx` (state,
  streaming), `Lane.tsx`, `Panels.tsx`, `Sidebar.tsx`. `public/bix.css` and
  `public/favicon.svg` are copies of `bix/`'s: the CSP only allows same-origin styles
  and images. Refresh them when the suite look changes.
- The suite is fully offline: HTTP clients (`models.client_factory`) and the `claude`
  subprocess are faked. `tests/fixtures/events/*.json` are provider event goldens;
  regenerate (`RECORD_EVENTS=1`) only for an intended change.
- `GIT_SHA`/`BUILT_AT` ARGs sit at the end of the runtime stage on purpose.

## Secrets and host setup (outside the repo)

- Keys live in `bix-infra/.env`: `BIX_AI_API_KEY` → `ANTHROPIC_API_KEY`,
  `BIX_AI_OPENROUTER_KEY` → `OPENROUTER_API_KEY`. No `.env` in `bix-ai/`. Check presence
  without printing: `docker exec apps-ai-router-1 sh -c 'test -n "$ANTHROPIC_API_KEY" && echo set || echo missing'`.
- `ACCESS_AUD` must be set for any mutating route to work (fails closed).
- **Ollama** (host systemd override) sets `OLLAMA_HOST=0.0.0.0` so the container can reach
  it; that's Ollama's bind address, not this repo's `config.OLLAMA_HOST` client knob.
- **AMD RX 6600M (gfx1032) runs Ollama on Vulkan, not ROCm.** The override needs
  `OLLAMA_VULKAN=1` and `OLLAMA_LLM_LIBRARY=vulkan`; do NOT set `HSA_OVERRIDE_GFX_VERSION`
  or any `*_VISIBLE_DEVICES`. Regression: `/api/ps` shows `size_vram: 0`, or
  `journalctl -u ollama` shows `library=cpu`.
- Ollama unloads models after ~5 min idle; the first turn after that is slow.

## Invariants and gotchas

- **Messages are immutable once complete.** An edit adds a version (same `version_group`
  and parent); the active path follows the newest child. Anchors are UTF-16 offsets into
  `content` and never move.
- **Notes never reach the model**; context.py never reads anchor bodies.
- **Pro is stateless per turn:** the whole assembled context goes in on stdin (argv is
  capped at 128 KB), `--no-session-persistence`, built-in tools off (`--tools ""`). The
  CLI never sees `ANTHROPIC_API_KEY`. The subprocess is always reaped on disconnect.
- **One uvicorn worker:** Pro's MCP run tokens live in this process.
- **Spend caps are checked before any request** to OpenRouter, against the `spend` table.
- **Failures never look like success:** a failed turn ends `error` then `done` with
  `status: "error"`, and the reply row keeps the partial text and the error.
- Long streams stay wrapped in `with_keepalive` (Cloudflare drops ~100 s idle streams).
- `turns.finish` is synchronous on purpose: it runs while a disconnected stream is being
  cancelled, where an await would be cancelled too.
- Model output is untrusted: the frontend must sanitise rendered Markdown; `main.py`'s CSP
  keeps images/fonts/styles same-origin.
- Outbound HTTP is `httpx.AsyncClient`; DB work runs via `db.run` (a worker thread).
