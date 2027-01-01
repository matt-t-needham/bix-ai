# CLAUDE.md — bix-ai

ai.Bix at `ai.bix.computer` (compose service `ai-router`, port 3005): a chat that works
like a commented document. One main thread, with side threads, notes and bookmarks
anchored to the exact text they came from. Models: local Ollama (the default), Claude
`pro` (the `claude` CLI on the subscription), Claude `api` (per-token) and OpenRouter
(personal key, server-side spend caps).

## Direction

- The rebuild plan is `bix-infra/plans/bix-ai/2026-12-10-doc-chat-rebuild.md`. Phase 1
  (core) is this backend plus the `frontend/` app (Vite + React + TS, phase 1b). Later
  phases add question lists, compaction and zoom-out, and richer editing. Phase 6 (agents)
  came early: Pro replies can start agents, and each one is a side thread. Judge new work
  against that plan.
- Compaction and background per-turn model calls are allowed again (plan, phase 3).
- Out of scope: shell and file tools (agents get web access only), memory, multi-user. The old app (agent mode, approvals,
  todo/outbox tools, prompt editor, `/v1/messages` proxy) is in git history only.

## Where to start

- `docs/api.md` is the HTTP/SSE contract the frontend codes against. Change it first,
  then the code.
- `context.py` is the heart: what the model sees on a main-thread turn, a thread turn and
  a fold summary. It only reads rows; `tests/test_context.py` pins its rules.
- `outline.py`: the map of a conversation (branches, notes and bookmarks, and where each came
  from), for `context.py` and `list_threads`. `titles.py`: Markdown → short plain titles.
- `db.py`: schema and every query (SQLite, `DATA_DIR/bix-ai.db`).
- `turns.py`: runs a turn (context → provider → SSE). `outcome.py`: what a call came to; stores
  the reply and writes the `spend` row and the `turn` log line. `agent_threads.py`: the same for
  each agent a Pro reply starts (its thread, anchor and messages).
- `streaming/events.py`: the provider interface and typed events. `providers.py` (Claude
  API, Ollama/OpenRouter with forge guardrails), `pro.py` (runs `claude -p`),
  `cli_stream.py` (sorts the CLI's output between the reply and its agents), `loop.py` (the
  tool loop). `models.py` picks the provider and checks a (mode, model) choice.
- `apptools.py`: ai.Bix's own app tools for every mode (none yet). `protools.py`: the Pro-only
  ones (`capabilities`, `list_threads`, `read_thread`). Pro reaches both through `bix_mcp.py`, an
  MCP forwarder to `/internal/mcp/*` with a per-run token. Each has a kind (`apptools.Tool`) and
  a manifest id `ai-router.<name>` in `bix-infra/capabilities.toml`.
- `sharedtools.py`: Matt's shared bix tools, run by a host service (bix-infra `mcp/toold.py`)
  over a Unix socket (`BIX_TOOLD_SOCKET`, `/bix-toold/ai-bix.sock` in the container). No tool
  code runs here: each turn lists them fresh (3 s cache) and every call is forwarded. Local,
  API, OpenRouter and Pro turns all get them; only names listed to that turn or run are
  forwarded, and one named like ai.Bix's own is skipped (ERROR). The service enforces the
  switches and logs the usage line, so ai.Bix must not do either for them. Unset, unreachable
  or a bad reply: no shared tools, a call is a tool error, ERROR once per state change, INFO
  on recovery; chat and ai.Bix's own tools go on.
- `capgate.py`: the switches on mcp.bix.computer (allowed = ceiling − toggles) for ai.Bix's own
  tools only, checked on every call through bix-infra's shared `capabilities.py`, mounted
  read-only (`CAPABILITIES_*` env). Unset or unloadable: every one is refused, chat goes on.
  Every gated call logs bix-infra's usage line (`tool call agent=ai-bix tool=<id> result=<…>
  ms=<n>`). `tests/fixtures/capabilities/` is a vendored copy of that module (the build can't
  see bix-infra): refresh it when it changes.
- `plugin/`: the Claude Code plugin Pro replies load: the `agents` skill, and
  `hooks/public_only.py`, which keeps page lookups off the private network.
- `main.py`: routes; serves `frontend/dist` when it exists.
- `evals/`: on-demand evals for the agents feature (`evals/README.md`). They use the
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
  → source range), `Markdown.tsx` (renders the map, no raw HTML; an agent's title
  line is one button), `turn.ts` (folds a reply's events, its agents' included, and lays them
  over the server's copy), `App.tsx` (state, streaming), `Lane.tsx`, `Panels.tsx`,
  `Sidebar.tsx`, `Status.tsx` (state shapes and words). `public/bix.css` and
  `public/favicon.svg` are copies of `bix/`'s: the CSP only allows same-origin styles
  and images. Refresh them when the suite look changes.
- The suite is fully offline: HTTP clients (`models.client_factory`) and the `claude`
  subprocess are faked. `tests/fixtures/events/*.json` are provider event goldens;
  regenerate (`RECORD_EVENTS=1`) only for an intended change. `tests/fixtures/cli/*.jsonl` are
  recorded CLI runs with agents, cut down to the fields `cli_stream.py` reads.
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
- **Notes reach every model**, cloud ones included, through the map (`outline.py`) that each turn
  gets. Thread summaries don't get it. An agent's brief must never be in it.
- **The map goes just before the user's latest message**, not in the system prompt: it changes
  often, and there it would empty a local model's prompt cache on every note.
- **`context.SYSTEM` explains the place** (threads, notes, versions, what a turn can't see) in every
  chat, before there is a map. A new word or state in the map, or a new feature, goes there too.
- **Anchor names are unique in a conversation and never change** (`db._new_name`): the user sees
  them and the model refers to things by them.
- **Pro is stateless per turn:** the whole assembled context goes in on stdin (argv is
  capped at 128 KB), `--no-session-persistence`, no settings files, an empty working
  directory. The CLI never sees `ANTHROPIC_API_KEY`. The subprocess is always reaped on
  disconnect, and a reply is stopped after `PRO_MAX_SECONDS`.
- **Pro's tools are `config.PRO_TOOLS`** (agents, skills, web) plus ours over MCP; the command
  line and `capabilities` are both built from it. Thread summaries get no tools and no plugin.
- **Never run Pro's web tools without the plugin.** Unguarded, WebFetch connects to the
  container, the other containers and the LAN. `pro.py` stops a reply whose CLI didn't load
  the plugin, and the hook blocks on any doubt (exit 2; the CLI takes any other code as "go
  ahead"). DNS rebinding still gets past it.
- **An agent becomes a thread when the CLI reports `task_started`**, not when the model asks:
  a start past the cap is refused and must leave nothing behind. `web-fetch` agents are page
  lookups: a status line, never a thread.
- **An agent's anchor is on a title line the server writes**, as a paragraph of its own, held
  back while the reply is in the middle of a text block. The partial reply is saved with it.
- **Agents' threads are read-only** (`db.get_users_thread` refuses), running or not. Later turns
  see each agent's title and answer, never its brief, and are told that the brief is hidden:
  otherwise models claim they never gave the agent a detail.
- **The CLI's `result.usage` leaves agents out** (`modelUsage` includes them), so each agent's
  tokens go on its own line and nothing is counted twice. Page lookups count on the reply or
  agent they ran for. The CLI reports an agent's output tokens too early, so those are estimates.
- **One uvicorn worker:** Pro's MCP run tokens live in this process.
- **Spend caps are checked before any request** to OpenRouter, against the `spend` table.
- **Failures never look like success:** a failed turn ends `error` then `done` with
  `status: "error"`, and the reply row keeps the partial text and the error.
- Long streams stay wrapped in `with_keepalive` (Cloudflare drops ~100 s idle streams).
- `outcome.finish` and `agent_threads.py` are synchronous on purpose: they run while a
  disconnected stream is being cancelled, where an await would be cancelled too.
- Model output is untrusted: the frontend must sanitise rendered Markdown; `main.py`'s CSP
  keeps images/fonts/styles same-origin.
- Outbound HTTP is `httpx.AsyncClient`; DB work runs via `db.run` (a worker thread).
