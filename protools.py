"""The tools only Pro replies get, through bix_mcp.py: what this run can do, and
the conversation's side threads, agents' included.

A run's token names its conversation (apptools.RunContext), and nothing outside
it can be read. Notes and bookmarks are never shown: they are the user's own.
"""
import logging
import sqlite3
from collections.abc import Callable

import apptools
import config
import db
from apptools import CallResult, RunContext
from streaming.events import ToolSpec

log = logging.getLogger("router")

# The CLI refuses a tool result over about 25k tokens outright.
TRANSCRIPT_MAX_CHARS = 60_000
LINE_MAX = 200

NOT_AVAILABLE = (
    "a shell or any way to run commands or code; files, on the user's computers or anywhere else; "
    "pages on a private network or behind a login; the user's notes and bookmarks; other "
    "conversations; doing anything after this reply has ended"
)


class BadCall(Exception):
    """Shown to the model as the tool's error."""


def _capabilities(_conn: sqlite3.Connection, run: RunContext) -> str:
    name = config.CLAUDE_MODELS.get(run.model, (run.model,))[0]
    tools = [*config.PRO_TOOLS.items(),
             *((t.name, t.description) for t in [*_specs(), *apptools.shared_offered(run)])]
    return "\n".join([
        f"Model: {name} ({run.model}).",
        "Tools:",
        *(f"- {tool}: {use}" for tool, use in tools),
        f"Agents at once: {run.max_agents}, counting every level, page lookups, and agents waiting "
        "for agents of their own. A start beyond that is refused. The user can change the number in "
        "Settings, for later replies.",
        "Agents have the same tools as you and no more.",
        f"Time limit for the whole reply, agents included: {round(config.PRO_MAX_SECONDS / 60)} minutes.",
        f"NOT available, to you or to any agent: {NOT_AVAILABLE}.",
    ])


def _line(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= LINE_MAX else text[:LINE_MAX - 1] + "…"


def _heading(conn: sqlite3.Connection, t: sqlite3.Row) -> str:
    if t["agent_title"] is not None:
        return f'Agent "{t["agent_title"]}"'
    return f'The user\'s thread on "{_line(db.get_anchor_row(conn, t["anchor_id"])["quote"])}"'


def _state(conn: sqlite3.Connection, t: sqlite3.Row) -> str:
    if t["agent_title"] is None:
        return "closed" if t["status"] == "done" else "open"
    if t["agent_state"] != "failed":
        return t["agent_state"]
    return f"failed: {db.active_path(conn, t['conversation_id'], t['id'])[-1]['error']}"


def _list_threads(conn: sqlite3.Connection, run: RunContext) -> str:
    threads = {t["id"]: t for t in conn.execute(
        "SELECT * FROM threads WHERE conversation_id = ? ORDER BY id", (run.conversation_id,))}
    if not threads:
        return "There are no side threads in this conversation."
    current = {a["id"] for a in db.conversation_full(conn, run.conversation_id)["anchors"] if a["active"]}
    lines = []
    for t in threads.values():
        parent = threads.get(t["parent_thread_id"])
        where = f"in: {_heading(conn, parent)}" if parent else "in: the main thread"
        who = "started by: the user"
        if t["agent_title"] is not None:
            by_agent = parent is not None and parent["agent_title"] is not None
            who = "started by: the agent it is in" if by_agent else "started by: you, in a reply"
        parts = [f"thread {t['id']}: {_heading(conn, t)}", who, where, f"state: {_state(conn, t)}"]
        if t["anchor_id"] not in current:
            parts.append("on a message the user has since replaced")
        if t["summary"]:
            parts.append(f"summary: {_line(t['summary'])}")
        lines.append("- " + "; ".join(parts))
    return "\n".join(["Use the number with read_thread. Never show it to the user.", *lines])


def _read_thread(conn: sqlite3.Connection, run: RunContext, thread: object) -> str:
    if not isinstance(thread, int) or isinstance(thread, bool):
        raise BadCall("`thread` must be a whole number from list_threads")
    row = conn.execute("SELECT * FROM threads WHERE id = ? AND conversation_id = ?",
                       (thread, run.conversation_id)).fetchone()
    if row is None:
        raise BadCall(f"There is no thread {thread} in this conversation. list_threads shows them.")
    is_agent = row["agent_title"] is not None
    names = {"user": "The instructions it was given", "assistant": "Its answer"} if is_agent else \
        {"user": "User", "assistant": "Assistant"}
    parts = [f"{_heading(conn, row)} ({_state(conn, row)})"]
    for m in db.active_path(conn, row["conversation_id"], row["id"]):
        unfinished = "" if m["status"] == "complete" else " (unfinished)"
        parts.append(f"{names[m['role']]}{unfinished}:\n{m['content'] or '(nothing)'}")
    if row["summary"] and not is_agent:
        parts.append(f"Summary: {row['summary']}")
    text = "\n\n".join(parts)
    if len(text) > TRANSCRIPT_MAX_CHARS:
        left_out = len(text) - TRANSCRIPT_MAX_CHARS
        text = f"{text[:TRANSCRIPT_MAX_CHARS]}\n\n[Cut here: {left_out} more characters aren't shown.]"
    return text


_NO_ARGS = {"type": "object", "properties": {}, "additionalProperties": False}
_PRO_ONLY: list[tuple[apptools.Tool, Callable[..., str]]] = [
    (apptools.Tool(ToolSpec("capabilities", "What you and your agents can and can't do in this reply: tools, how many "
              "agents may run at once, the model, the time limit, and what isn't available.",
              _NO_ARGS), "read"), _capabilities),
    (apptools.Tool(ToolSpec("list_threads", "The side threads in this conversation, agents' included: title or quoted "
              "passage, who started each, its state, a one-line summary, and the number to give to "
              "read_thread.", _NO_ARGS), "read"), _list_threads),
    (apptools.Tool(ToolSpec("read_thread", "Everything in one side thread. For an agent's thread that includes the "
              "full instructions it was given.",
              {"type": "object", "required": ["thread"], "additionalProperties": False,
               "properties": {"thread": {"type": "integer", "description": "from list_threads"}}}),
     "read"), _read_thread),
]
_TOOLS = {tool.spec.name: (tool.spec, fn) for tool, fn in _PRO_ONLY}
OWN_NAMES = {*(t.spec.name for t in apptools.BUILTIN), *_TOOLS}   # a shared tool may not reuse these


def defined() -> list[apptools.Tool]:
    """ai.Bix's own tools a Pro run can reach: the app tools, then the Pro-only ones.
    The shared bix tools (sharedtools.py) come on top, from the host service."""
    return [*apptools.BUILTIN, *(tool for tool, _ in _PRO_ONLY)]


def _specs() -> list[ToolSpec]:
    return [t.spec for t in defined()]


def mcp_entry(t: ToolSpec) -> dict:
    return {"name": t.name, "description": t.description, "inputSchema": t.input_schema}


def tool_list() -> list[dict]:
    return [mcp_entry(t) for t in _specs()]


async def execute(run: RunContext, name: str, args: dict) -> CallResult:
    """Run one tool for a Pro run."""
    if name not in _TOOLS:
        return await apptools.execute(run, name, args)
    spec, fn = _TOOLS[name]
    wanted = set(spec.input_schema["properties"])
    if set(args) != wanted:
        takes = ", ".join(sorted(wanted)) or "no arguments"
        return CallResult(f"{name} takes {takes}; it was given {', '.join(sorted(args)) or 'nothing'}.",
                          "bad_input")
    try:
        return CallResult(await db.run(lambda conn: fn(conn, run, **args)))
    except BadCall as e:
        return CallResult(str(e), "bad_input")
