"""ai.Bix: a doc-style chat. FastAPI routes per docs/api.md.

Storage is db.py (SQLite), what the model sees is context.py, model calls
are turns.py over streaming/. Mutating /api routes need a Cloudflare Access
login (access.py). frontend/dist, when built, is served at /.
"""
import logging
import logging.handlers
import re
import sqlite3
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TypeVar

# Logging first, so every module's logger inherits the handlers. Stamps are
# UTC whatever the container's TZ (suite log standard).
_FMT = "%(asctime)s %(levelname)s %(name)s %(message)s"
logging.Formatter.converter = time.gmtime
logging.basicConfig(level=logging.INFO, format=_FMT)
log = logging.getLogger("router")
try:
    Path("logs").mkdir(exist_ok=True)
    _fh = logging.handlers.RotatingFileHandler(Path("logs") / "app.log",
                                               maxBytes=10_000_000, backupCount=3)
    _fh.setFormatter(logging.Formatter(_FMT))
    logging.getLogger().addHandler(_fh)
except OSError:
    log.exception("app.log handler setup FAILED; logging to stdout only")

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse  # noqa: E402
from pydantic import BaseModel, Field, ValidationError  # noqa: E402

import access  # noqa: E402
import apptools  # noqa: E402
import capgate  # noqa: E402
import config  # noqa: E402
import db  # noqa: E402
import models  # noqa: E402
import protools  # noqa: E402
import sharedtools  # noqa: E402
import system  # noqa: E402
import turns  # noqa: E402
from sse import with_keepalive  # noqa: E402

FRONTEND_DIST = Path(__file__).parent / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await db.run(db.migrate)
    capgate.load()
    stale = await db.run(db.fail_interrupted)
    if stale:
        log.warning("marked %d replies left streaming by a restart as interrupted", stale)
    yield


app = FastAPI(lifespan=lifespan)

_POLICY = (b"img-src 'self' data: blob:; media-src 'self' blob:; font-src 'self' data:; "
           b"style-src 'self' 'unsafe-inline'")


class _FetchPolicy:
    """Images, media, fonts and stylesheets only from this origin: rendered
    model text can't leak what a model read through a remote URL. Plain ASGI,
    so streamed responses pass through untouched."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        async def send_with_policy(message):
            if message["type"] == "http.response.start":
                message["headers"] = [*message.get("headers", []),
                                      (b"content-security-policy", _POLICY)]
            await send(message)
        await self.inner(scope, receive, send_with_policy if scope["type"] == "http" else send)


app.add_middleware(_FetchPolicy)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


@app.exception_handler(db.NotFound)
async def _not_found(_r: Request, e: db.NotFound) -> JSONResponse:
    return _error(404, str(e))


@app.exception_handler(db.Conflict)
async def _conflict(_r: Request, e: db.Conflict) -> JSONResponse:
    return _error(409, str(e))


@app.exception_handler(db.Invalid)
async def _invalid(_r: Request, e: db.Invalid) -> JSONResponse:
    return _error(400, str(e))


_MUTATING = {"POST", "PUT", "PATCH", "DELETE"}


class _AccessGate:
    """Every mutating /api request needs a verified Access login. Plain ASGI
    (not BaseHTTPMiddleware) so SSE streams and disconnects pass straight through."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if (scope["type"] == "http" and scope["path"].startswith("/api/")
                and scope["method"] in _MUTATING and not access.allowed(Request(scope))):
            await _error(403, "Needs a Cloudflare Access login on ai.bix.computer")(scope, receive, send)
            return
        await self.inner(scope, receive, send)


app.add_middleware(_AccessGate)

M = TypeVar("M", bound=BaseModel)


async def _body(request: Request, model: type[M]) -> M:
    raw = await request.body()
    if len(raw) > config.MAX_BODY_BYTES:
        raise db.Invalid("Request body too large")
    try:
        return model.model_validate_json(raw or b"{}")
    except ValidationError as e:
        raise db.Invalid(f"Invalid request: {e.errors(include_url=False)}") from e


def _sse(gen) -> StreamingResponse:
    return StreamingResponse(with_keepalive(gen, config.KEEPALIVE_SECONDS),
                             media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ── Request bodies ────────────────────────────────────────────────────────────

class ConversationIn(BaseModel):
    title: str | None = None
    mode: str | None = None
    model: str | None = None


class MessageIn(BaseModel):
    content: str
    mode: str | None = None
    model: str | None = None


class AnchorIn(BaseModel):
    message_id: int
    kind: str
    start: int
    end: int
    quote: str
    body: str | None = None


class NoteIn(BaseModel):
    body: str


class DraftIn(BaseModel):
    thread_id: int | None = None
    body: str


class SettingsIn(BaseModel):
    max_agents: int = Field(strict=True, ge=1, le=config.MAX_AGENTS_LIMIT)


async def _choice(body: ConversationIn | MessageIn, conv: dict | None) -> tuple[str, str]:
    mode = body.mode or (conv["mode"] if conv else models.default()["mode"])
    model = body.model or (conv["model"] if conv and mode == conv["mode"] else None)
    if model is None:
        raise db.Invalid(f"Pick a model for mode {mode}")
    refused = await models.refusal(mode, model)
    if refused:
        status, message = refused
        raise (db.Invalid(message) if status == 400 else _Unavailable(message))
    return mode, model


class _Unavailable(Exception):
    pass


@app.exception_handler(_Unavailable)
async def _unavailable(_r: Request, e: _Unavailable) -> JSONResponse:
    return _error(503, str(e))


# ── Basics ────────────────────────────────────────────────────────────────────

@app.get("/healthz")
async def healthz():
    return {"ok": True}


@app.get("/version")
async def version():
    return {"git_sha": config.GIT_SHA, "built_at": config.BUILT_AT}


@app.get("/api/models")
async def list_models():
    return await models.catalogue(await db.run(db.spent_today_usd, "openrouter"))


@app.get("/api/settings")
async def get_settings():
    return await db.run(db.get_settings)


@app.put("/api/settings")
async def put_settings(request: Request):
    body = await _body(request, SettingsIn)
    return await db.run(db.set_max_agents, body.max_agents)


@app.get("/api/system")
async def system_reading():
    return await system.reading()


# ── Conversations ─────────────────────────────────────────────────────────────

@app.get("/api/conversations")
async def conversations():
    return {"conversations": await db.run(db.list_conversations)}


@app.post("/api/conversations", status_code=201)
async def create_conversation(request: Request):
    body = await _body(request, ConversationIn)
    if body.mode is None and body.model is None:
        mode, model = models.default()["mode"], models.default()["model"]
    else:
        mode, model = await _choice(body, None)
    return await db.run(db.create_conversation, mode, model, body.title or "")


@app.get("/api/conversations/{conv_id}")
async def get_conversation(conv_id: int):
    return await db.run(db.conversation_full, conv_id)


@app.patch("/api/conversations/{conv_id}")
async def patch_conversation(conv_id: int, request: Request):
    body = await _body(request, ConversationIn)
    mode = model = None
    if body.mode is not None or body.model is not None:
        mode, model = await _choice(body, await db.run(db.get_conversation, conv_id))
    return await db.run(lambda c: db.update_conversation(c, conv_id, title=body.title,
                                                         mode=mode, model=model))


@app.delete("/api/conversations/{conv_id}")
async def delete_conversation(conv_id: int):
    await db.run(db.delete_conversation, conv_id)
    return {"ok": True}


@app.put("/api/conversations/{conv_id}/draft")
async def put_draft(conv_id: int, request: Request):
    body = await _body(request, DraftIn)

    def save(conn):
        db.get_conversation(conn, conv_id)
        if body.thread_id is not None and db.get_thread_row(conn, body.thread_id)["conversation_id"] != conv_id:
            raise db.NotFound(f"Thread {body.thread_id} is not in conversation {conv_id}")
        db.set_draft(conn, conv_id, body.thread_id, body.body)
    await db.run(save)
    return {"ok": True}


# ── Messages ──────────────────────────────────────────────────────────────────

_TITLE_MAX = 80
_LINE_MARKERS = re.compile(r"^\s*(?:#{1,6}\s+|(?:>\s*)+|(?:[-*+]|\d+[.)])\s+(?:\[[ xX]\]\s+)?)")
_INLINE = [
    (re.compile(r"!?\[([^\]]*)\]\([^)]*\)"), r"\1"),                        # links, images → text
    (re.compile(r"<(https?://[^>\s]+)>"), r"\1"),                           # autolinks
    (re.compile(r"`+([^`]*)`+"), r"\1"),                                    # inline code
    (re.compile(r"(\*\*|__|~~)(?=\S)(.+?)(?<=\S)\1"), r"\2"),               # strong, strikethrough
    (re.compile(r"(?<![\w*])([*_])(?=\S)(.+?)(?<=\S)\1(?![\w*])"), r"\2"),  # emphasis
    (re.compile(r"\*\*|__|~~|`"), ""),                                      # unpaired leftovers
]
_ESCAPABLE = "\\`*_{}[]()#+-.!>~|"
_ESCAPE = re.compile(r"\\([" + re.escape(_ESCAPABLE) + r"])")
_HELD = 0xE000   # private-use code points hold escaped characters out of the inline passes


def _plain(line: str) -> str:
    """One Markdown line as plain text: block markers and inline syntax removed."""
    if re.match(r"^\s*(?:```|~~~|(?:[-*_]\s*){3,}$)", line):
        return ""   # code fence or thematic break: no text of its own
    text = _LINE_MARKERS.sub("", line, count=1)
    text = _ESCAPE.sub(lambda m: chr(_HELD + _ESCAPABLE.index(m[1])), text)
    for pattern, repl in _INLINE:
        text = pattern.sub(repl, text)
    text = "".join(_ESCAPABLE[ord(c) - _HELD] if _HELD <= ord(c) < _HELD + len(_ESCAPABLE) else c
                   for c in text)
    return " ".join(text.split())


def _title_from(content: str) -> str:
    """The first non-empty line as plain text, cut on a word boundary (docs/api.md)."""
    text = next((t for t in map(_plain, content.splitlines()) if t), "")
    if len(text) <= _TITLE_MAX:
        return text
    cut = text[:_TITLE_MAX - 1]   # room for the ellipsis
    if not text[_TITLE_MAX - 1].isspace() and " " in cut:
        cut = cut[:cut.rindex(" ")]   # drop the partial word
    return cut.rstrip(" ,;:-") + "…"


@app.post("/api/conversations/{conv_id}/messages")
async def post_message(conv_id: int, request: Request):
    body = await _body(request, MessageIn)
    if not body.content.strip():
        raise db.Invalid("Empty message")
    conv = await db.run(db.get_conversation, conv_id)
    mode, model = await _choice(body, conv)

    def start(conn):
        if not conv["title"]:
            db.update_conversation(conn, conv_id, title=_title_from(body.content))
        if (mode, model) != (conv["mode"], conv["model"]):
            db.update_conversation(conn, conv_id, mode=mode, model=model)
        return db.start_turn(conn, conv_id, None, body.content, mode, model)
    user_id, reply_id = await db.run(start)
    return _sse(turns.stream_reply(conv_id=conv_id, thread_id=None, user_id=user_id,
                                   reply_id=reply_id, mode=mode, model=model))


def _open_thread(conn: sqlite3.Connection, thread_id: int) -> sqlite3.Row:
    thread = db.get_users_thread(conn, thread_id)
    if thread["status"] == "done":
        raise db.Conflict("This thread is done")
    return thread


@app.post("/api/threads/{thread_id}/messages")
async def post_thread_message(thread_id: int, request: Request):
    body = await _body(request, MessageIn)
    if not body.content.strip():
        raise db.Invalid("Empty message")
    thread = await db.run(_open_thread, thread_id)
    conv_id = thread["conversation_id"]
    mode, model = await _choice(body, await db.run(db.get_conversation, conv_id))
    user_id, reply_id = await db.run(db.start_turn, conv_id, thread_id, body.content, mode, model)
    return _sse(turns.stream_reply(conv_id=conv_id, thread_id=thread_id, user_id=user_id,
                                   reply_id=reply_id, mode=mode, model=model))


@app.post("/api/messages/{message_id}/edit")
async def edit_message(message_id: int, request: Request):
    body = await _body(request, MessageIn)
    if not body.content.strip():
        raise db.Invalid("Empty message")
    old = await db.run(db.get_message_row, message_id)
    if old["thread_id"] is not None:
        await db.run(_open_thread, old["thread_id"])
    conv_id = old["conversation_id"]
    mode, model = await _choice(body, await db.run(db.get_conversation, conv_id))
    user_id, reply_id = await db.run(db.start_edit, message_id, body.content, mode, model)
    return _sse(turns.stream_reply(conv_id=conv_id, thread_id=old["thread_id"], user_id=user_id,
                                   reply_id=reply_id, mode=mode, model=model))


@app.post("/api/messages/{message_id}/activate")
async def activate_version(message_id: int):
    old = await db.run(db.get_message_row, message_id)
    if old["thread_id"] is not None:
        await db.run(_open_thread, old["thread_id"])
    return await db.run(db.activate, message_id)


@app.get("/api/messages/{message_id}/versions")
async def message_versions(message_id: int):
    return await db.run(db.versions, message_id)


# ── Anchors and threads ───────────────────────────────────────────────────────

@app.post("/api/conversations/{conv_id}/anchors", status_code=201)
async def create_anchor(conv_id: int, request: Request):
    b = await _body(request, AnchorIn)
    return await db.run(lambda c: db.create_anchor(c, conv_id, message_id=b.message_id, kind=b.kind,
                                                   start=b.start, end=b.end, quote=b.quote,
                                                   body=b.body))


@app.patch("/api/anchors/{anchor_id}")
async def patch_anchor(anchor_id: int, request: Request):
    body = await _body(request, NoteIn)
    return await db.run(db.update_note, anchor_id, body.body)


@app.delete("/api/anchors/{anchor_id}")
async def delete_anchor(anchor_id: int):
    await db.run(db.delete_anchor, anchor_id)
    return {"ok": True}


@app.post("/api/threads/{thread_id}/done")
async def thread_done(thread_id: int):
    await db.run(_open_thread, thread_id)
    try:
        summary = await turns.summarise_thread(thread_id)
    except turns.SummaryFailed as e:
        return _error(502, f"Couldn't write the thread's summary: {e}")
    return await db.run(db.mark_done, thread_id, summary)


# ── Pro's MCP forwarder (bix_mcp.py) ──────────────────────────────────────────

_INTERNAL_CLIENTS = {"127.0.0.1", "::1"}
_TUNNEL_HEADERS = ("cf-connecting-ip", "cf-ray", "x-forwarded-for", "cf-access-jwt-assertion")


def _run_for(request: Request) -> apptools.RunContext | None:
    """The open run this request's token names; only from inside the
    container, never via the tunnel."""
    if (request.client is None or request.client.host not in _INTERNAL_CLIENTS
            or any(h in request.headers for h in _TUNNEL_HEADERS)):
        return None
    return apptools.run_context(request.headers.get("x-bix-run-token", ""))


class ToolCallIn(BaseModel):
    name: str
    arguments: dict = {}


@app.get("/internal/mcp/tools")
async def internal_tools(request: Request):
    run = _run_for(request)
    if run is None:
        return _error(403, "Not an open run")
    shared = await sharedtools.offer()
    apptools.set_shared_offered(run, shared)   # only these shared tools may be called in this run
    return {"tools": [*(t for t in protools.tool_list() if capgate.offered(t["name"])),
                      *(protools.mcp_entry(t) for t in shared)]}


@app.post("/internal/mcp/tool")
async def internal_tool(request: Request):
    run = _run_for(request)
    if run is None:
        return _error(403, "Not an open run")
    call = await _body(request, ToolCallIn)
    offered = {t.name for t in apptools.shared_offered(run)}
    done = await sharedtools.execute(call.name, call.arguments, offered,
                                     lambda n, a: protools.execute(run, n, a))
    return {"text": done.text, "is_error": done.is_error}


# ── Frontend ──────────────────────────────────────────────────────────────────

@app.get("/{path:path}")
async def frontend(path: str) -> Response:
    """frontend/dist, with unknown paths falling back to index.html (SPA)."""
    if path.startswith(("api/", "internal/")):
        return _error(404, "Not found")
    root = FRONTEND_DIST.resolve()
    if not (root / "index.html").is_file():
        return Response("ai.Bix: the frontend isn't built yet (frontend/dist).",
                        media_type="text/plain", status_code=503)
    target = (root / path).resolve()
    if path and target.is_file() and root in target.parents:
        return FileResponse(target)
    return FileResponse(root / "index.html")
