"""SQLite storage: the schema and every query. One file in DATA_DIR.

Functions take an open connection and are synchronous; routes call them via
`run()`, which opens a connection in a worker thread, commits and closes.
Messages are immutable once complete: an edit adds a new version (same
version_group, same parent), so anchor offsets never drift.

A lane is one linear conversation: the main thread (thread_id NULL) or one
side thread. Within a lane, messages form a tree by parent_id; the active
path follows the newest child at each step, which is the newest version,
unless an older version was picked (`active_versions`, see `activate`).
"""
import asyncio
import sqlite3
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeVar

import config
import questions

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id         INTEGER PRIMARY KEY,
    title      TEXT NOT NULL DEFAULT '',
    mode       TEXT NOT NULL,
    model      TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id               INTEGER PRIMARY KEY,
    conversation_id  INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    thread_id        INTEGER REFERENCES threads(id) ON DELETE CASCADE,
    parent_id        INTEGER REFERENCES messages(id) ON DELETE CASCADE,
    role             TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content          TEXT NOT NULL DEFAULT '',
    mode             TEXT,
    model            TEXT,
    version_group    INTEGER,
    version          INTEGER NOT NULL DEFAULT 1,
    status           TEXT NOT NULL CHECK (status IN ('complete', 'streaming', 'error')),
    error            TEXT,
    input_tokens     INTEGER,
    output_tokens    INTEGER,
    tokens_estimated INTEGER,
    created_at       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_lane ON messages(conversation_id, thread_id);
CREATE TABLE IF NOT EXISTS anchors (
    id              INTEGER PRIMARY KEY,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    message_id      INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    start_offset    INTEGER NOT NULL,
    end_offset      INTEGER NOT NULL,
    quote           TEXT NOT NULL,
    kind            TEXT NOT NULL CHECK (kind IN ('thread', 'note', 'bookmark', 'questions')),
    body            TEXT,
    created_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS threads (
    id                      INTEGER PRIMARY KEY,
    conversation_id         INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    anchor_id               INTEGER NOT NULL REFERENCES anchors(id) ON DELETE CASCADE,
    parent_thread_id        INTEGER REFERENCES threads(id) ON DELETE CASCADE,
    status                  TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'done')),
    summary                 TEXT,
    folded_after_message_id INTEGER REFERENCES messages(id) ON DELETE SET NULL,
    created_at              TEXT NOT NULL,
    done_at                 TEXT,
    agent_title             TEXT,   -- null: the user's own thread
    agent_state             TEXT CHECK (agent_state IN ('running', 'done', 'failed', 'stopped'))
);
CREATE TABLE IF NOT EXISTS question_items (
    id                     INTEGER PRIMARY KEY,
    anchor_id              INTEGER NOT NULL REFERENCES anchors(id) ON DELETE CASCADE,
    idx                    INTEGER NOT NULL,
    text                   TEXT NOT NULL,
    state                  TEXT NOT NULL DEFAULT 'open' CHECK (state IN ('open', 'answered')),
    answered_by            TEXT CHECK (answered_by IN ('model', 'user')),
    answered_in_message_id INTEGER REFERENCES messages(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS compactions (
    id              INTEGER PRIMARY KEY,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    last_message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    summary         TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS turn_summaries (
    message_id INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
    summary    TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS drafts (
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    lane            INTEGER NOT NULL,   -- thread id, or 0 for the main thread
    body            TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    PRIMARY KEY (conversation_id, lane)
);
CREATE TABLE IF NOT EXISTS spend (
    id            INTEGER PRIMARY KEY,
    ts            TEXT NOT NULL,
    provider      TEXT NOT NULL,
    model         TEXT NOT NULL,
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    est_usd       REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS spend_ts ON spend(provider, ts);
-- A version picked with the version switcher; no row means the newest.
CREATE TABLE IF NOT EXISTS active_versions (
    version_group INTEGER PRIMARY KEY,
    message_id    INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS settings (
    name  TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);
"""


# Columns added to `threads` after it went live, for databases that already have the table.
_THREAD_COLUMNS = {
    "agent_title": "TEXT",
    "agent_state": "TEXT CHECK (agent_state IN ('running', 'done', 'failed', 'stopped'))",
}


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def db_path() -> Path:
    return config.DATA_DIR / config.DB_FILE


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = path or db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(SCHEMA)
    return conn


def migrate(conn: sqlite3.Connection) -> None:
    """Bring an older database up to SCHEMA. Run once at startup, before any request."""
    have = {row["name"] for row in conn.execute("PRAGMA table_info(threads)")}
    for name, kind in _THREAD_COLUMNS.items():
        if name not in have:
            conn.execute(f"ALTER TABLE threads ADD COLUMN {name} {kind}")


R = TypeVar("R")


def run_sync(fn: Callable[..., R], *args: object, **kwargs: object) -> R:
    """fn(conn, *args, **kwargs) on a fresh connection, committed."""
    conn = connect()
    try:
        result = fn(conn, *args, **kwargs)
        conn.commit()
        return result
    finally:
        conn.close()


async def run(fn: Callable[..., R], *args: object) -> R:
    """fn(conn, *args) in a worker thread, committed."""
    return await asyncio.to_thread(run_sync, fn, *args)


class NotFound(Exception):
    pass


class Conflict(Exception):
    pass


class Invalid(Exception):
    pass


# ── Conversations ─────────────────────────────────────────────────────────────

def conversation_dict(row: sqlite3.Row) -> dict:
    return {k: row[k] for k in ("id", "title", "mode", "model", "created_at", "updated_at")}


def list_conversations(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("SELECT * FROM conversations ORDER BY updated_at DESC, id DESC").fetchall()
    return [conversation_dict(r) for r in rows]


def get_conversation(conn: sqlite3.Connection, conv_id: int) -> dict:
    row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
    if row is None:
        raise NotFound(f"Unknown conversation: {conv_id}")
    return conversation_dict(row)


def create_conversation(conn: sqlite3.Connection, mode: str, model: str, title: str = "") -> dict:
    ts = now()
    cur = conn.execute(
        "INSERT INTO conversations (title, mode, model, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        (title, mode, model, ts, ts))
    return get_conversation(conn, int(cur.lastrowid or 0))


def update_conversation(conn: sqlite3.Connection, conv_id: int, *, title: str | None = None,
                        mode: str | None = None, model: str | None = None) -> dict:
    get_conversation(conn, conv_id)
    conn.execute(
        "UPDATE conversations SET title = COALESCE(?, title), mode = COALESCE(?, mode), "
        "model = COALESCE(?, model), updated_at = ? WHERE id = ?",
        (title, mode, model, now(), conv_id))
    return get_conversation(conn, conv_id)


def delete_conversation(conn: sqlite3.Connection, conv_id: int) -> None:
    get_conversation(conn, conv_id)
    conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))


def touch_conversation(conn: sqlite3.Connection, conv_id: int) -> None:
    conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now(), conv_id))


# ── Messages ──────────────────────────────────────────────────────────────────

def message_dict(conn: sqlite3.Connection, row: sqlite3.Row) -> dict:
    count = conn.execute("SELECT COUNT(*) FROM messages WHERE version_group = ?",
                         (row["version_group"],)).fetchone()[0]
    # Both counts 0: the reply ended before the provider reported any. Unknown, not zero.
    usage = None
    if row["role"] == "assistant" and (row["input_tokens"] or row["output_tokens"]):
        usage = {"input_tokens": row["input_tokens"] or 0, "output_tokens": row["output_tokens"],
                 "estimated": bool(row["tokens_estimated"])}
    return {
        "id": row["id"], "thread_id": row["thread_id"], "parent_id": row["parent_id"],
        "role": row["role"], "content": row["content"], "mode": row["mode"], "model": row["model"],
        "version_group": row["version_group"], "version": row["version"], "version_count": count,
        "status": row["status"], "error": row["error"], "usage": usage,
        "created_at": row["created_at"],
    }


def get_message_row(conn: sqlite3.Connection, message_id: int) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
    if row is None:
        raise NotFound(f"Unknown message: {message_id}")
    return row


def get_message(conn: sqlite3.Connection, message_id: int) -> dict:
    return message_dict(conn, get_message_row(conn, message_id))


def active_path(conn: sqlite3.Connection, conv_id: int, thread_id: int | None) -> list[sqlite3.Row]:
    """The lane's messages in order, following at each step the picked
    version if there is one, else the newest child."""
    rows = conn.execute(
        "SELECT * FROM messages WHERE conversation_id = ? AND thread_id IS ? ORDER BY id",
        (conv_id, thread_id)).fetchall()
    picked = {r["message_id"] for r in conn.execute(
        "SELECT v.message_id FROM active_versions v JOIN messages m ON m.id = v.message_id "
        "WHERE m.conversation_id = ?", (conv_id,))}
    children: dict[int | None, list[sqlite3.Row]] = {}
    for r in rows:
        children.setdefault(r["parent_id"], []).append(r)
    path: list[sqlite3.Row] = []
    node: int | None = None
    while children.get(node):
        kids = children[node]
        step = next((k for k in kids if k["id"] in picked), kids[-1])
        path.append(step)
        node = step["id"]
    return path


def ancestry(conn: sqlite3.Connection, message_id: int) -> list[sqlite3.Row]:
    """The message and its parents within its lane, root first."""
    chain: list[sqlite3.Row] = []
    node: int | None = message_id
    while node is not None:
        row = get_message_row(conn, node)
        chain.append(row)
        node = row["parent_id"]
    return chain[::-1]


def insert_message(conn: sqlite3.Connection, *, conv_id: int, thread_id: int | None,
                   parent_id: int | None, role: str, content: str, status: str,
                   mode: str | None = None, model: str | None = None,
                   version_group: int | None = None, version: int = 1) -> int:
    cur = conn.execute(
        "INSERT INTO messages (conversation_id, thread_id, parent_id, role, content, mode, model, "
        "version_group, version, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (conv_id, thread_id, parent_id, role, content, mode, model, version_group, version,
         status, now()))
    mid = int(cur.lastrowid or 0)
    if version_group is None:
        conn.execute("UPDATE messages SET version_group = ? WHERE id = ?", (mid, mid))
    touch_conversation(conn, conv_id)
    return mid


def start_turn(conn: sqlite3.Connection, conv_id: int, thread_id: int | None, content: str,
               mode: str, model: str) -> tuple[int, int]:
    """Append a user message to the lane's active path and an empty streaming
    assistant reply after it. Returns (user id, assistant id)."""
    path = active_path(conn, conv_id, thread_id)
    parent = path[-1]["id"] if path else None
    user_id = insert_message(conn, conv_id=conv_id, thread_id=thread_id, parent_id=parent,
                             role="user", content=content, status="complete")
    reply_id = insert_message(conn, conv_id=conv_id, thread_id=thread_id, parent_id=user_id,
                              role="assistant", content="", status="streaming",
                              mode=mode, model=model)
    set_draft(conn, conv_id, thread_id, "")
    return user_id, reply_id


def start_edit(conn: sqlite3.Connection, message_id: int, content: str,
               mode: str, model: str) -> tuple[int, int]:
    """A new version of a user message (same parent and version group), then
    an empty streaming reply. The old version and everything after it stay."""
    old = get_message_row(conn, message_id)
    if old["role"] != "user":
        raise Invalid("Only your own messages can be edited")
    version = conn.execute("SELECT MAX(version) FROM messages WHERE version_group = ?",
                           (old["version_group"],)).fetchone()[0] + 1
    conn.execute("DELETE FROM active_versions WHERE version_group = ?", (old["version_group"],))
    user_id = insert_message(conn, conv_id=old["conversation_id"], thread_id=old["thread_id"],
                             parent_id=old["parent_id"], role="user", content=content,
                             status="complete", version_group=old["version_group"],
                             version=version)
    reply_id = insert_message(conn, conv_id=old["conversation_id"], thread_id=old["thread_id"],
                              parent_id=user_id, role="assistant", content="",
                              status="streaming", mode=mode, model=model)
    return user_id, reply_id


def finish_message(conn: sqlite3.Connection, message_id: int, *, content: str, status: str,
                   error: str | None, input_tokens: int, output_tokens: int,
                   estimated: bool, model: str | None = None) -> None:
    """`model` is for an agent's reply, whose model isn't known when it starts."""
    conn.execute(
        "UPDATE messages SET content = ?, status = ?, error = ?, input_tokens = ?, "
        "output_tokens = ?, tokens_estimated = ?, model = COALESCE(?, model) "
        "WHERE id = ? AND status = 'streaming'",
        (content, status, error, input_tokens, output_tokens, int(estimated), model, message_id))


def save_partial(conn: sqlite3.Connection, message_id: int, content: str) -> None:
    conn.execute("UPDATE messages SET content = ? WHERE id = ? AND status = 'streaming'",
                 (content, message_id))


def fail_interrupted(conn: sqlite3.Connection) -> int:
    """Replies and agents left running by a restart can never finish; say so."""
    cur = conn.execute("UPDATE messages SET status = 'error', error = 'interrupted by a restart' "
                       "WHERE status = 'streaming'")
    for t in conn.execute("SELECT id FROM threads WHERE agent_state = 'running'").fetchall():
        finish_agent(conn, t["id"], "stopped", None)
    return cur.rowcount


def activate(conn: sqlite3.Connection, message_id: int) -> dict:
    """Make this version of a message the one its lane's active path follows
    (with whatever came after it on that branch)."""
    row = get_message_row(conn, message_id)
    conn.execute("INSERT INTO active_versions (version_group, message_id) VALUES (?, ?) "
                 "ON CONFLICT (version_group) DO UPDATE SET message_id = excluded.message_id",
                 (row["version_group"], message_id))
    touch_conversation(conn, row["conversation_id"])
    return message_dict(conn, row)


def versions(conn: sqlite3.Connection, message_id: int) -> dict:
    row = get_message_row(conn, message_id)
    rows = conn.execute("SELECT * FROM messages WHERE version_group = ? ORDER BY version",
                        (row["version_group"],)).fetchall()
    return {"version_group": row["version_group"], "versions": [message_dict(conn, r) for r in rows]}


# ── Anchors and threads ───────────────────────────────────────────────────────

def anchor_dict(row: sqlite3.Row, active_ids: set[int]) -> dict:
    return {"id": row["id"], "message_id": row["message_id"], "kind": row["kind"],
            "start": row["start_offset"], "end": row["end_offset"], "quote": row["quote"],
            "body": row["body"], "active": row["message_id"] in active_ids,
            "created_at": row["created_at"]}


def thread_dict(row: sqlite3.Row) -> dict:
    return {k: row[k] for k in ("id", "anchor_id", "parent_thread_id", "status", "summary",
                                "folded_after_message_id", "agent_title", "agent_state",
                                "created_at", "done_at")}


def get_thread_row(conn: sqlite3.Connection, thread_id: int) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM threads WHERE id = ?", (thread_id,)).fetchone()
    if row is None:
        raise NotFound(f"Unknown thread: {thread_id}")
    return row


def get_users_thread(conn: sqlite3.Connection, thread_id: int) -> sqlite3.Row:
    """A thread that is about to be changed: an agent's thread is read-only."""
    row = get_thread_row(conn, thread_id)
    if row["agent_title"] is not None:
        raise Conflict("An agent's thread can't be changed")
    return row


def get_anchor_row(conn: sqlite3.Connection, anchor_id: int) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM anchors WHERE id = ?", (anchor_id,)).fetchone()
    if row is None:
        raise NotFound(f"Unknown anchor: {anchor_id}")
    return row


def utf16_slice(text: str, start: int, end: int) -> str | None:
    """text[start:end] counted in UTF-16 code units (JavaScript string
    indices); None when the range is out of bounds or splits a surrogate pair."""
    raw = text.encode("utf-16-le")
    if not 0 <= start < end <= len(raw) // 2:
        return None
    try:
        return raw[2 * start:2 * end].decode("utf-16-le")
    except UnicodeDecodeError:
        return None


def create_anchor(conn: sqlite3.Connection, conv_id: int, *, message_id: int, kind: str,
                  start: int, end: int, quote: str, body: str | None) -> dict:
    if kind not in ("thread", "note", "bookmark"):
        raise Invalid(f"Unknown anchor kind: {kind}")
    msg = get_message_row(conn, message_id)
    if msg["conversation_id"] != conv_id:
        raise NotFound(f"Message {message_id} is not in conversation {conv_id}")
    if msg["status"] != "complete":
        raise Conflict("Only a finished message can be anchored")
    if utf16_slice(msg["content"], start, end) != quote:
        raise Invalid("quote doesn't match the message text at start..end (UTF-16 offsets)")
    return _insert_anchor(conn, msg, kind=kind, start=start, end=end, quote=quote,
                          body=body if kind == "note" else None)


def _insert_anchor(conn: sqlite3.Connection, msg: sqlite3.Row, *, kind: str, start: int, end: int,
                   quote: str, body: str | None = None, agent_title: str | None = None) -> dict:
    conv_id = msg["conversation_id"]
    cur = conn.execute(
        "INSERT INTO anchors (conversation_id, message_id, start_offset, end_offset, quote, kind, "
        "body, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (conv_id, msg["id"], start, end, quote, kind, body, now()))
    anchor_id = int(cur.lastrowid or 0)
    out: dict = {"anchor": anchor_dict(get_anchor_row(conn, anchor_id), {msg["id"]})}
    if kind == "thread":
        cur = conn.execute(
            "INSERT INTO threads (conversation_id, anchor_id, parent_thread_id, agent_title, "
            "agent_state, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (conv_id, anchor_id, msg["thread_id"], agent_title,
             None if agent_title is None else "running", now()))
        out["thread"] = thread_dict(get_thread_row(conn, int(cur.lastrowid or 0)))
    touch_conversation(conn, conv_id)
    return out


def start_agent(conn: sqlite3.Connection, *, reply_id: int, reply_text: str, title: str,
                title_line: str, brief: str) -> dict:
    """The thread for an agent that the reply `reply_id` just started, anchored to the title
    line, which is the last thing in `reply_text`. That text is saved too, so the anchor
    still fits if the reply never gets to finish."""
    if not reply_text.endswith(title_line):
        raise ValueError("an agent's title line must be the last thing in the reply")
    save_partial(conn, reply_id, reply_text)
    msg = get_message_row(conn, reply_id)
    end = len(reply_text.encode("utf-16-le")) // 2
    out = _insert_anchor(conn, msg, kind="thread", start=end - len(title_line.encode("utf-16-le")) // 2,
                         end=end, quote=title_line, agent_title=title)
    lane = {"conv_id": msg["conversation_id"], "thread_id": out["thread"]["id"]}
    brief_id = insert_message(conn, **lane, parent_id=None, role="user", content=brief,
                              status="complete")
    agent_reply = insert_message(conn, **lane, parent_id=brief_id, role="assistant", content="",
                                 status="streaming", mode="pro")
    out["messages"] = [get_message(conn, brief_id), get_message(conn, agent_reply)]
    return out


def finish_agent(conn: sqlite3.Connection, thread_id: int, state: str, answer: str | None) -> None:
    """Close an agent's thread, folded at the reply that started it."""
    conn.execute("UPDATE threads SET status = 'done', agent_state = ?, summary = ?, done_at = ?, "
                 "folded_after_message_id = (SELECT message_id FROM anchors WHERE id = anchor_id) "
                 "WHERE id = ? AND agent_state = 'running'", (state, answer, now(), thread_id))


def update_note(conn: sqlite3.Connection, anchor_id: int, body: str) -> dict:
    row = get_anchor_row(conn, anchor_id)
    if row["kind"] != "note":
        raise Conflict("Only a note has text")
    conn.execute("UPDATE anchors SET body = ? WHERE id = ?", (body, anchor_id))
    return anchor_dict(get_anchor_row(conn, anchor_id), _active_ids(conn, row["conversation_id"]))


def delete_anchor(conn: sqlite3.Connection, anchor_id: int) -> None:
    row = get_anchor_row(conn, anchor_id)
    if row["kind"] not in ("note", "bookmark"):
        raise Conflict("Only notes and bookmarks can be deleted")
    conn.execute("DELETE FROM anchors WHERE id = ?", (anchor_id,))


def lane_of_thread(conn: sqlite3.Connection, thread: sqlite3.Row) -> tuple[sqlite3.Row, sqlite3.Row]:
    """(anchor, anchored message) for a thread."""
    anchor = get_anchor_row(conn, thread["anchor_id"])
    return anchor, get_message_row(conn, anchor["message_id"])


def mark_done(conn: sqlite3.Connection, thread_id: int, summary: str) -> dict:
    """Fold a thread back: record its summary and the newest message on its
    parent lane's active path as the fold point."""
    thread = get_users_thread(conn, thread_id)
    if thread["status"] == "done":
        raise Conflict("Thread is already done")
    parent_path = active_path(conn, thread["conversation_id"], thread["parent_thread_id"])
    fold_at = parent_path[-1]["id"] if parent_path else None
    conn.execute("UPDATE threads SET status = 'done', summary = ?, folded_after_message_id = ?, "
                 "done_at = ? WHERE id = ?", (summary, fold_at, now(), thread_id))
    touch_conversation(conn, thread["conversation_id"])
    return thread_dict(get_thread_row(conn, thread_id))


# ── Question lists ────────────────────────────────────────────────────────────

def _utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def add_questions(conn: sqlite3.Connection, message_id: int) -> None:
    """A finished reply that asks two or more questions gets a `questions` anchor, from the
    first to the last of them, with an item for each."""
    msg = get_message_row(conn, message_id)
    text = msg["content"]
    # An agent's title line is the server's own text, even when it reads as a question.
    titles = [(r["start_offset"], r["end_offset"]) for r in conn.execute(
        "SELECT a.start_offset, a.end_offset FROM anchors a JOIN threads t ON t.anchor_id = a.id "
        "WHERE a.message_id = ? AND t.agent_title IS NOT NULL", (message_id,))]
    found = [q for q in questions.find(text)
             if not any(start <= _utf16_len(text[:q.start]) < end for start, end in titles)]
    if len(found) < 2:
        return
    first, last = found[0].start, found[-1].end
    made = _insert_anchor(conn, msg, kind="questions", start=_utf16_len(text[:first]),
                          end=_utf16_len(text[:last]), quote=text[first:last])
    conn.executemany("INSERT INTO question_items (anchor_id, idx, text) VALUES (?, ?, ?)",
                     [(made["anchor"]["id"], i, q.text) for i, q in enumerate(found)])


def question_items(conn: sqlite3.Connection, conv_id: int) -> list[dict]:
    """Every item in the conversation. One the model marked is open again while the message
    that answered it is off the active path: the user has replaced that answer."""
    active = _active_ids(conn, conv_id)
    items = []
    for q in conn.execute(
            "SELECT q.*, a.message_id FROM question_items q JOIN anchors a ON a.id = q.anchor_id "
            "WHERE a.conversation_id = ? ORDER BY q.anchor_id, q.idx", (conv_id,)):
        answered = q["state"] == "answered" and (
            q["answered_by"] == "user" or q["answered_in_message_id"] in active)
        items.append({"id": q["id"], "anchor_id": q["anchor_id"], "message_id": q["message_id"],
                      "index": q["idx"], "text": q["text"],
                      "state": "answered" if answered else "open",
                      "answered_by": q["answered_by"] if answered else None,
                      "answered_in_message_id": q["answered_in_message_id"] if answered else None})
    return items


def _question(conn: sqlite3.Connection, item_id: int) -> dict:
    row = conn.execute("SELECT a.conversation_id FROM question_items q JOIN anchors a "
                       "ON a.id = q.anchor_id WHERE q.id = ?", (item_id,)).fetchone()
    if row is None:
        raise NotFound(f"Unknown question: {item_id}")
    return next(q for q in question_items(conn, row["conversation_id"]) if q["id"] == item_id)


def set_question(conn: sqlite3.Connection, item_id: int, state: str) -> dict:
    """The user's own word on a question, whatever the model said."""
    _question(conn, item_id)   # NotFound before anything is written
    conn.execute("UPDATE question_items SET state = ?, answered_by = ?, answered_in_message_id = NULL "
                 "WHERE id = ?", (state, "user" if state == "answered" else None, item_id))
    return _question(conn, item_id)


def model_answered(conn: sqlite3.Connection, item_id: int, reply_id: int) -> None:
    """The model, writing `reply_id`, says the message it replies to answers this question.
    An item that is already answered stays as it is."""
    if _question(conn, item_id)["state"] == "open":
        conn.execute("UPDATE question_items SET state = 'answered', answered_by = 'model', "
                     "answered_in_message_id = ? WHERE id = ?",
                     (get_message_row(conn, reply_id)["parent_id"], item_id))


# ── Drafts ────────────────────────────────────────────────────────────────────

def set_draft(conn: sqlite3.Connection, conv_id: int, thread_id: int | None, body: str) -> None:
    lane = thread_id or 0
    if body:
        conn.execute("INSERT INTO drafts (conversation_id, lane, body, updated_at) VALUES (?, ?, ?, ?) "
                     "ON CONFLICT (conversation_id, lane) DO UPDATE SET body = excluded.body, "
                     "updated_at = excluded.updated_at", (conv_id, lane, body, now()))
    else:
        conn.execute("DELETE FROM drafts WHERE conversation_id = ? AND lane = ?", (conv_id, lane))


# ── Whole conversation ────────────────────────────────────────────────────────

def _active_ids(conn: sqlite3.Connection, conv_id: int) -> set[int]:
    ids = {r["id"] for r in active_path(conn, conv_id, None)}
    for t in conn.execute("SELECT id FROM threads WHERE conversation_id = ?", (conv_id,)):
        ids |= {r["id"] for r in active_path(conn, conv_id, t["id"])}
    return ids


def conversation_full(conn: sqlite3.Connection, conv_id: int) -> dict:
    conv = get_conversation(conn, conv_id)
    threads = conn.execute("SELECT * FROM threads WHERE conversation_id = ? ORDER BY id",
                           (conv_id,)).fetchall()
    messages = [message_dict(conn, r) for r in active_path(conn, conv_id, None)]
    for t in threads:
        messages += [message_dict(conn, r) for r in active_path(conn, conv_id, t["id"])]
    active = {m["id"] for m in messages}
    anchors = conn.execute("SELECT * FROM anchors WHERE conversation_id = ? ORDER BY id",
                           (conv_id,)).fetchall()
    drafts = conn.execute("SELECT * FROM drafts WHERE conversation_id = ?", (conv_id,)).fetchall()
    return {
        "conversation": conv,
        "messages": messages,
        "anchors": [anchor_dict(a, active) for a in anchors],
        "threads": [thread_dict(t) for t in threads],
        "question_items": question_items(conn, conv_id),
        "drafts": [{"thread_id": d["lane"] or None, "body": d["body"], "updated_at": d["updated_at"]}
                   for d in drafts],
    }


# ── Spend ─────────────────────────────────────────────────────────────────────

def record_spend(conn: sqlite3.Connection, provider: str, model: str, input_tokens: int,
                 output_tokens: int, est_usd: float) -> None:
    conn.execute("INSERT INTO spend (ts, provider, model, input_tokens, output_tokens, est_usd) "
                 "VALUES (?, ?, ?, ?, ?, ?)",
                 (now(), provider, model, input_tokens, output_tokens, round(est_usd, 6)))


def spent_today_usd(conn: sqlite3.Connection, provider: str) -> float:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    total = conn.execute("SELECT COALESCE(SUM(est_usd), 0) FROM spend WHERE provider = ? AND ts >= ?",
                         (provider, today)).fetchone()[0]
    return round(float(total), 6)


# ── Settings ──────────────────────────────────────────────────────────────────

def get_settings(conn: sqlite3.Connection) -> dict:
    row = conn.execute("SELECT value FROM settings WHERE name = 'max_agents'").fetchone()
    return {"max_agents": row["value"] if row else config.DEFAULT_MAX_AGENTS}


def set_max_agents(conn: sqlite3.Connection, value: int) -> dict:
    conn.execute("INSERT INTO settings (name, value) VALUES ('max_agents', ?) "
                 "ON CONFLICT (name) DO UPDATE SET value = excluded.value", (value,))
    return get_settings(conn)
