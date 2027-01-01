# ai.Bix HTTP/SSE API

The contract between the FastAPI backend and the `frontend/` app. Everything is
JSON over `/api/*`, same origin. Plan: `bix-infra/plans/bix-ai/2026-12-10-doc-chat-rebuild.md`.

Conventions:

- Ids are integers. Times are ISO-8601 UTC strings (`"2026-12-10T08:00:00Z"`).
- Errors are `{"error": "<message>"}` with a 4xx/5xx status.
- **Every mutating request** (POST/PATCH/PUT/DELETE) needs a Cloudflare Access login on
  ai.bix.computer (the `Cf-Access-Jwt-Assertion` header Access adds, from a same-origin
  page). Without it: `403 {"error": "Needs a Cloudflare Access login on ai.bix.computer"}`.
  Reads don't check it.
- A **model choice** is a pair `{"mode", "model"}`. `mode` is one of `local` (Ollama on
  the HTPC), `pro` (Claude via the `claude` CLI on the subscription), `api` (Claude
  per-token API) and `openrouter`.
- **Anchor offsets** (`start`, `end`) index the message's markdown source (`content`) in
  **UTF-16 code units**, i.e. JavaScript string indices, end exclusive. `quote` must equal
  `content.slice(start, end)`; the server checks it and answers `400` if not.

## Models

`GET /api/models`

```json
{
  "default": {"mode": "local", "model": "qwen4:35b-a3b"},
  "local":      {"ok": true, "models": [{"name": "qwen4:35b-a3b", "loaded": true}]},
  "pro":        {"models": [{"id": "claude-opus-5-5", "name": "Opus 5.5"}]},
  "api":        {"configured": true, "models": [{"id": "claude-opus-5-5", "name": "Opus 5.5"}]},
  "openrouter": {"configured": true, "source": "live", "default": "qwen/qwen3-coder",
                 "models": [{"id": "qwen/qwen3-coder", "name": "Qwen3 Coder",
                             "prompt_usd_per_m": 0.3, "completion_usd_per_m": 1.2}],
                 "spend": {"today_usd": 0.0123, "day_cap_usd": 5.0, "request_cap_usd": 0.5}}
}
```

`local.ok` is false (with `"message"`) when Ollama is unreachable; the list then holds
the static fallback. `default` is local-first.

## Conversations (L1)

`GET /api/conversations` → newest first.

```json
{"conversations": [{"id": 3, "title": "Garden plan", "mode": "local", "model": "qwen4:35b-a3b",
                    "created_at": "…", "updated_at": "…"}]}
```

`POST /api/conversations` body `{"title"?: str, "mode"?: str, "model"?: str}` → `201` the
conversation object. Missing mode/model take the default. A new conversation's title is
`""`; the first main-thread message sets it to the message's first non-empty line as plain
text (Markdown syntax stripped, links reduced to their text), cut on a word boundary with
`…` when longer than 80 chars.

`PATCH /api/conversations/{id}` body any of `{"title", "mode", "model"}` → the conversation.

`DELETE /api/conversations/{id}` → `{"ok": true}` (deletes everything in it).

## One conversation (L2 data)

`GET /api/conversations/{id}`

```json
{
  "conversation": {"id": 3, "title": "Garden plan", "mode": "local", "model": "qwen4:35b-a3b",
                   "created_at": "…", "updated_at": "…"},
  "messages": [
    {"id": 10, "thread_id": null, "parent_id": null, "role": "user",
     "content": "What should I plant?", "mode": null, "model": null,
     "version_group": 10, "version": 1, "version_count": 2,
     "status": "complete", "error": null, "usage": null, "created_at": "…"},
    {"id": 11, "thread_id": null, "parent_id": 10, "role": "assistant",
     "content": "Tomatoes and **basil**.", "mode": "local", "model": "qwen4:35b-a3b",
     "version_group": 11, "version": 1, "version_count": 1,
     "status": "complete", "error": null,
     "usage": {"input_tokens": 0, "output_tokens": 6, "estimated": true}, "created_at": "…"}
  ],
  "anchors": [
    {"id": 4, "message_id": 11, "kind": "thread", "name": "Tomatoes", "start": 0, "end": 8,
     "quote": "Tomatoes", "body": null, "active": true, "created_at": "…"},
    {"id": 5, "message_id": 11, "kind": "note", "name": "basil", "start": 13, "end": 22,
     "quote": "**basil**", "body": "buy seeds", "active": true, "created_at": "…"}
  ],
  "threads": [
    {"id": 2, "anchor_id": 4, "parent_thread_id": null, "status": "done",
     "summary": "Cherry tomatoes suit the balcony.", "folded_after_message_id": 11,
     "agent_title": null, "agent_state": null, "created_at": "…", "done_at": "…"}
  ],
  "question_items": [],
  "drafts": [{"thread_id": null, "body": "And herbs?", "updated_at": "…"}]
}
```

- `messages` holds the **active path** of the main thread (`thread_id: null`) and of every
  thread, each in order. The active path follows the newest version of each message.
- `status` is `complete`, `streaming` (a reply in progress) or `error` (with `error`
  text; `content` holds whatever arrived). Only `complete` messages can be anchored.
- `usage` is null on user messages and on a reply whose tokens were never reported: one
  still streaming, or one that failed or was stopped first.
- `anchors` lists every anchor in the conversation, including those on older versions;
  `active: false` means its message is no longer on an active path (it was edited).
- `kind`: `thread`, `note`, `bookmark`, or `questions` (server-made, phase 2).
- `name`: made by the server from the quote as plain text (at most 48 characters), or an
  agent's title. Unique in the conversation, whatever the kind and ignoring case: the second
  "basil" is "basil (2)". It never changes. A thread's name is its anchor's. The model gets the
  same names, so show them.
- `agent_title` and `agent_state` are null for the user's own threads; see "Agents".
- `question_items` (phase 2): `{"id", "anchor_id", "index", "text", "state": "open"|"answered", "answered_by": "model"|"user"|null, "answered_in_message_id"}`.

## Sending a message (SSE)

- Main thread: `POST /api/conversations/{id}/messages`
- In a thread: `POST /api/threads/{id}/messages` (`409` if the thread is done, or is an
  agent's)

Body `{"content": str, "mode"?: str, "model"?: str}`. Mode/model default to the
conversation's; a main-thread message that names them also makes them the conversation's
default. The reply is `text/event-stream`. Each event is `event: <name>\ndata: <json>\n\n`;
lines starting with `:` are keepalives (ignore them).

| Event | Data | When |
|---|---|---|
| `user_message` | message object (above) | first |
| `assistant_message` | message object, `status: "streaming"`, empty `content` | second |
| `status` | `{"message": "qwen4:35b-a3b evaluating prompt… 12s"}` | slow-model heartbeat, or a web search or page lookup in a Pro reply (`"Looking up example.com"`), any time |
| `thinking` | `{"text": "…"}` | reasoning delta (models that stream it) |
| `text` | `{"text": "…"}` | answer delta; append in order |
| `tool_call` | `{"id", "name", "input"}` | an app tool ran (today only Matt's shared bix tools). Never sent for Pro replies |
| `tool_result` | `{"id", "content", "is_error"}` | its result |
| `agent_started` | `{"thread", "anchor", "messages": [brief, reply]}` | Pro: an agent started (see "Agents") |
| `agent_event` | `{"thread_id", "message_id", "event", "data"}` | Pro: a `text`, `thinking` or `status` event that belongs to an agent's reply |
| `agent_finished` | `{"thread", "message"}` | Pro: an agent finished, failed or was stopped |
| `usage` | `{"input_tokens", "output_tokens", "estimated": bool, "ttft_ms", "elapsed_ms"}` | once, near the end; `ttft_ms` is to the first answer text (thinking excluded) |
| `error` | `{"message": "…", "quota": bool}` | the turn failed; `quota` = Pro subscription limit hit |
| `done` | `{"user_message_id", "assistant_message_id", "status": "complete"|"error"}` | always last |

Example:

```
event: user_message
data: {"id": 12, "thread_id": null, "role": "user", "content": "And herbs?", …}

event: assistant_message
data: {"id": 13, "thread_id": null, "role": "assistant", "status": "streaming", "content": "", …}

event: text
data: {"text": "Basil, "}

event: text
data: {"text": "mint and chives."}

event: usage
data: {"input_tokens": 0, "output_tokens": 5, "estimated": true, "ttft_ms": 900, "elapsed_ms": 4100}

event: done
data: {"user_message_id": 12, "assistant_message_id": 13, "status": "complete"}
```

A failed turn ends `error` then `done` with `status: "error"`; the assistant row keeps
its partial text and `error`. Errors before the stream starts (unknown model, cap
refusal before any user message is stored, bad body) are plain JSON 4xx/5xx instead.
An OpenRouter spend-cap refusal arrives as an `error` event (the user message is kept).
If the client disconnects mid-reply the reply stops and is stored as `error: "interrupted"`.
A Pro reply that runs past its time limit (20 minutes) stops the same way, with an `error`
event that says so.

## Agents

While Claude Pro writes a reply, on the main thread or in a side thread, it can start agents.
Each agent gets its own side thread. Other modes can't start agents.

An agent's thread is a normal thread object, with two fields set:

```json
{"id": 7, "anchor_id": 12, "parent_thread_id": null, "status": "open", "summary": null,
 "folded_after_message_id": null, "agent_title": "Compare Wi-Fi 7 routers",
 "agent_state": "running", "created_at": "…", "done_at": null}
```

- `agent_title`: what the agent was asked, as plain text: one line, at most 80 characters.
- `agent_state`: `running`, then `done`, `failed` or `stopped`. `status` is `open` while the
  agent runs and `done` once it has ended, however it ended. `folded_after_message_id` is then
  the reply that started it.
- `summary`: the agent's answer, when `agent_state` is `done`; otherwise null.
- **Messages:** exactly two. The `user` message is the brief the agent was given. The
  `assistant` message is its own text (`mode: "pro"`). Its `model` is null until the agent has
  said something, because an agent can run on another model than the reply. It ends
  `complete`, or `error` with the reason in `error` and whatever text arrived.
- **Anchor:** kind `thread`, on a line with the agent's title in the reply that started it.
  The server writes that line as a paragraph of its own, so `quote` is the title as Markdown
  source (special characters escaped): show `agent_title` instead. Unlike the anchors a client
  makes, it can be on a message that is still `streaming`. Its offsets stay valid, because text
  is only ever added after it.
- **Agents can start agents.** The new thread's `parent_thread_id` is the thread of the agent
  that started it, and its anchor is in that agent's reply.
- **Read-only:** sending to an agent's thread, editing or activating a message in it and
  marking it done are all `409`, whether or not it has ended. Anchoring text in its finished
  reply works, and makes a normal nested thread.

The events, all on the stream of the reply that the user's message started:

1. The title line arrives as `text` (for a nested agent, as an `agent_event` with `text` for the
   agent that started it). It's part of that reply: append it like any other text.
2. `agent_started` follows. `thread` and `anchor` are the new objects, `messages` the brief and
   the empty `streaming` reply.
3. `agent_event`s carry the agent's output: `event` and `data` are the name and data of a normal
   `text`, `thinking` or `status` event, for the message `message_id` in thread `thread_id`. Text
   comes a block at a time, not word by word. Events of different agents and of the reply itself
   are mixed together.
4. `agent_finished` carries the thread and the agent's reply as stored. Replace the local copies
   with them.

```
event: text
data: {"text": "I'll have an agent compare them."}

event: text
data: {"text": "\n\nCompare Wi-Fi 7 routers"}

event: agent_started
data: {"thread": {"id": 7, "agent_state": "running", …}, "anchor": {"id": 12, "message_id": 13, "start": 34, "end": 57, "quote": "Compare Wi-Fi 7 routers", …}, "messages": [{"id": 14, "role": "user", …}, {"id": 15, "role": "assistant", "status": "streaming", …}]}

event: agent_event
data: {"thread_id": 7, "message_id": 15, "event": "status", "data": {"message": "Searching the web for wi-fi 7 router prices"}}

event: agent_event
data: {"thread_id": 7, "message_id": 15, "event": "text", "data": {"text": "The cheapest of the three is…"}}

event: agent_finished
data: {"thread": {"id": 7, "status": "done", "agent_state": "done", "summary": "The cheapest of the three is…", …}, "message": {"id": 15, "status": "complete", …}}
```

- One agent failing doesn't fail the reply. An agent that was refused a start (too many at once)
  leaves no thread, no line and no event.
- If the reply itself fails, agents still running end as `failed`, or as `stopped` at the time
  limit: their `agent_finished` events come before the reply's `error`.
- If the client disconnects, running agents end as `stopped`, keeping their partial text. After
  an app restart the same goes for any that were left running.
- **What later turns see**, in every mode: the title and answer of each agent the reply started,
  or why it has no answer. Not the brief, and not the agents those agents started.

## Editing your message

`POST /api/messages/{id}/edit` body `{"content": str, "mode"?: str, "model"?: str}`.
Only `user` messages. Creates a new version (same `version_group`, `version + 1`, same
parent) that becomes the active path, then streams a fresh reply exactly like sending a
message. The `user_message` event carries the new version. Anchors and threads on the old
version and its replies stay where they were (`active: false`).

`GET /api/messages/{id}/versions`

```json
{"version_group": 10, "versions": [{"id": 10, "version": 1, "content": "…", …},
                                   {"id": 14, "version": 2, "content": "…", …}]}
```

`POST /api/messages/{id}/activate` (no body) → the message object. Makes that version
of the message the one its lane's active path follows (with the replies that came after
it on that branch), for the UI and for the model's context alike. The version switcher
("‹ 2/3 ›") calls it. A later edit of the message makes its new version active again.
`409` if the message is in a done thread.

## Anchors, threads, notes, bookmarks

`POST /api/conversations/{id}/anchors`

```json
{"message_id": 11, "kind": "thread", "start": 0, "end": 8, "quote": "Tomatoes"}
```

`kind` is `thread`, `note` or `bookmark`; a `note` may carry `"body"`. → `201`:

```json
{"anchor": {"id": 4, "message_id": 11, "kind": "thread", …},
 "thread": {"id": 2, "anchor_id": 4, "parent_thread_id": null, "status": "open", …}}
```

`thread` is present only for kind `thread`. Anchoring a message that is inside a thread
makes a nested thread (`parent_thread_id` = that thread).

`PATCH /api/anchors/{id}` body `{"body": str}` → the anchor. Notes only. The client calls
this debounced on every keystroke; the last write wins.

`DELETE /api/anchors/{id}` → `{"ok": true}`. Notes and bookmarks only (`409` for threads).

`POST /api/threads/{id}/done` (no body) → the thread, now `status: "done"` with
`summary` and `folded_after_message_id`. The server writes the summary with one model
call (the thread's last-used model, else the conversation's) and records the fold point:
the newest message on the parent's active path (main, or the parent thread). `400` if
the thread has no complete reply yet; `502` with the reason if the summary call fails
(the thread stays open). In the main thread's model context, the thread's quote, full
transcript and summary appear right after the fold point.

## What the model sees of all this

Every turn, in every mode, gets a map of the conversation just before the user's latest message:
every thread, agent, note and bookmark, nested under the thread it is in, with its name, quote,
where the quote is from, and its state. Notes come with their text, closed threads with their
summary, open ones with the last exchange (not for a thread the turn is inside). Things on a
replaced version of a message say so. A thread turn gets the whole map too, but still no main
messages after its anchor. The map still names things made on those, quoting the passage and
the message it is in. A map over 16,000 characters is shortened, and says so. There is none
while the conversation has nothing to map. An agent sees only its brief, but can call
`list_threads`, which gives the same map with thread numbers and agents' answers.

```
[Map of this conversation, from the app, as it is now]
Main thread (you are replying here)
- Thread "Tomatoes" (closed)
  Made on "Tomatoes", in the reply to "What should I plant?"
  Summary: Cherry tomatoes suit the balcony.
- Note "basil"
  Made on "**basil**", in the reply to "What should I plant?"
  The note says: buy seeds
[End of the map. The user's message follows.]
```

## Drafts

`PUT /api/conversations/{id}/draft` body `{"thread_id": null|int, "body": str}` →
`{"ok": true}`. One draft per lane (main or a thread); an empty body clears it. Drafts come
back in `GET /api/conversations/{id}`. Sending a message clears that lane's draft.

## Settings

One set of settings for the app, the same on every device.

`GET /api/settings` → `{"max_agents": 4}`

`PUT /api/settings` body `{"max_agents": int}` → the settings as saved. `max_agents` is how
many agents one Claude Pro reply may run at once: a JSON integer from 1 to 10 (default 4),
used from the next reply. Anything else, including `"4"`, `4.0`, `true` or a missing field,
is `400` and changes nothing.

## System

`GET /api/system` → a live reading of the HTPC. The settings panel polls it while open.

```json
{"cpu_percent": 12.5,
 "ram": {"used_bytes": 15032385536, "total_bytes": 66643939328},
 "gpu": {"ok": true, "models": [{"name": "qwen4:35b-a3b", "vram_bytes": 7301444403}]}}
```

- `cpu_percent` (all cores, 0 to 100) is measured over a quarter of a second, so the route
  takes at least that long.
- A reading that failed is `null`, never 0.
- `gpu.models` lists the loaded local models and the GPU memory each one holds. Empty with
  `ok: true` means nothing is loaded, which is normal. When Ollama can't be reached, or its
  answer makes no sense, it is `{"ok": false, "message": "…"}` with no `models`.

## Other routes

- `GET /healthz` → `{"ok": true}`; `GET /version` → `{"git_sha", "built_at"}`.
- `GET /internal/mcp/tools`, `POST /internal/mcp/tool`: Pro runs' MCP forwarder only
  (per-run token, from inside the container). Not for the frontend. Tools switched off on
  mcp.bix.computer are left out of the list and refused on call (`is_error`), checked on every
  call (`capgate.py`). The list also carries Matt's shared bix tools, from the host tool
  service (`sharedtools.py`); their calls are forwarded there, which applies the switches to
  them, and a call fails (`is_error`) when the service can't be reached.
- Everything else serves `frontend/dist` (SPA: unknown paths get `index.html`).

## Appendix: log lines

`logs/app.log` (`<timestamp> <LEVEL> <component> <message>`, UTC). One line per model
call or agent, component `turn`, so the metrics dashboard can chart it:

```
2026-12-10 08:00:04,123 INFO turn kind=main conv=3 thread=- msg=13 mode=local model=qwen4:35b-a3b status=complete in=0 out=5 est=1 ttft_ms=900 elapsed_ms=4100 usd=0.000000
2026-12-10 08:01:10,002 ERROR turn kind=thread conv=3 thread=2 msg=15 mode=pro model=claude-sonnet-5-5 status=error in=0 out=0 est=0 ttft_ms=0 elapsed_ms=2200 usd=0.000000 err="usage limit reached"
```

- `kind`: `main`, `thread`, `summary` (a thread's fold summary; `msg=-`) or `agent` (one line
  per agent, with its own thread and reply).
- `thread`, `msg`: ids or `-`. `est=1` means token counts are estimated (chars/4). For an
  agent, `in` is as reported and `out` is the estimate.
- Each token is counted on one line only. A reply's line leaves out the agents it started, but
  includes its page lookups (which run as agents in the CLI).
- `usd`: advisory cost (Claude API price table, OpenRouter listed prices; 0 for local and Pro).
- `err` is last and quoted; it appears only on `status=error` lines, which log at `ERROR`.
- Every call also adds a row to the SQLite `spend` table (ts, provider, model, tokens, est. USD).
