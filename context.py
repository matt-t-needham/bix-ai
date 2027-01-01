"""What the model sees: context assembly for main-thread and side-thread turns.

The rules (plan "What the model sees"):
- Main turn: system prompt; the latest compaction summary, if any; main
  messages after it in order; at each done thread's fold point, a block with
  its quoted text, full transcript and summary; open question items with ids.
- After a reply that started agents: one block with each one's title and answer, or
  why it has none. It stands alone (no ids), so any model can use it.
- Thread turn: main messages up to and including the anchored message; the
  quoted text; the chain of parent threads (each up to the message the next
  one hangs off); this thread's messages. No main messages after the anchored one, though
  the map names things made on them, quoting the passage and the message it is in.
- Every turn: the map of the whole conversation (outline.py), just before the user's latest
  message: branches, notes and bookmarks by name, with where each came from. See _with_map for
  why it goes there and not in the system prompt.

This module only reads rows. It returns (system, messages) with messages in
the canonical shape providers take: alternating user/assistant, plain-text
content, starting with the user. Only complete messages are included.
"""
import sqlite3
from dataclasses import dataclass

import db
import outline

# How the place works, in every chat from its first message, so that the map and the bracketed
# blocks mean something when they turn up. It never changes, so prompt caches keep it.
SYSTEM = (
    "You are ai.Bix, a helpful assistant in a chat that works like a commented document. Answer in "
    "Markdown. Be direct and accurate; say when you're unsure.\n\n"
    "# Where you are\n"
    "A conversation has one main thread and can have branches. The user selects a passage in any "
    "message, yours or their own, and makes one of these on it:\n"
    "- A side thread: a separate conversation with you about that passage. It can have side threads "
    "of its own. While it is open, the thread it came from doesn't get its messages. When the user "
    "closes it, they are added there with a summary, after the newest message at that moment.\n"
    "- A note: the user's own writing, attached to the passage.\n"
    "- A bookmark: a marked passage, with no text.\n"
    "Some models can also start agents: each works on its own job in a side thread and reports back. "
    "Only the user can make, change, close or delete threads, notes and bookmarks. You can suggest "
    "one, but never say you made one. If the user edits a message, a new version replaces it and "
    "what followed; things made on the old version stay there.\n\n"
    "# What you can see\n"
    "You are always in one thread, and your reply goes only there. You see its messages and what led "
    "to it, closed threads included. Of any other branch you see only what the map says, which can "
    "be just an excerpt: don't guess the rest. Say what's missing, or read it if you have a tool "
    "for that.\n"
    "The map comes just before the user's latest message once there is something to show. It is added "
    "by the app, not written by the user. It lists every branch, note and bookmark, each indented "
    "under the thread it is in, with the passage it was made on and where that passage is. \"You are "
    "replying here\" marks your thread.\n\n"
    "# Using it\n"
    "Names are unique and the user sees the same ones, so call things by name. Use notes and other "
    "branches when they bear on the question, and point out when they contradict each other or you. "
    "A note is not a request. Don't describe the map, or bring up what doesn't matter to the question."
)

THREAD_SYSTEM = (
    "\n\n# This turn\n"
    "You are in a side thread, not the main one. Focus on its passage and the question at hand. You "
    "see the conversation it came from only up to the message with that passage. The map can also "
    "name things that came later."
)

SUMMARY_SYSTEM = (
    "Summarise this side thread in two to four sentences: what was asked about the quoted "
    "passage and what was concluded or decided. Plain prose, no preamble."
)


@dataclass
class Context:
    system: str
    messages: list[dict]


# An item is (role, text, at): `at` is the id of the lane message it is, or
# that it follows (a fold block), so a compaction can cut the list there.
Item = tuple[str, str, int]


def _quote(text: str) -> str:
    return "\n".join("> " + line for line in text.splitlines()) or "> "


def _path(conn: sqlite3.Connection, conv_id: int, thread_id: int | None,
          upto: int | None) -> list[sqlite3.Row]:
    """The lane's active path, or, with `upto`, the branch that leads to that
    message (it may be an older version, off the active path)."""
    if upto is None:
        return db.active_path(conn, conv_id, thread_id)
    return db.ancestry(conn, upto)


def _lane(conn: sqlite3.Connection, conv_id: int, thread_id: int | None,
          upto: int | None = None) -> list[Item]:
    """Items for one lane, in order, with done child threads folded in after
    the message each folded at. With `upto`, stops after that message (its
    own fold blocks excluded: they came after it; its agents ran as part of it)."""
    folds: dict[int, list[sqlite3.Row]] = {}
    agents: dict[int, list[sqlite3.Row]] = {}
    for t in conn.execute(
            "SELECT * FROM threads WHERE conversation_id = ? AND parent_thread_id IS ? "
            "AND status = 'done' AND folded_after_message_id IS NOT NULL ORDER BY done_at, id",
            (conv_id, thread_id)):
        kind = folds if t["agent_title"] is None else agents
        kind.setdefault(t["folded_after_message_id"], []).append(t)
    items: list[Item] = []
    for m in _path(conn, conv_id, thread_id, upto):
        if m["status"] == "complete" and m["content"]:
            items.append((m["role"], m["content"], m["id"]))
        if m["id"] in agents:
            items.append(("user", _agents_block(conn, agents[m["id"]]), m["id"]))
        if m["id"] == upto:
            break
        for t in folds.get(m["id"], []):
            items.append(("user", _fold_block(conn, t), m["id"]))
    return items


def _transcript(items: list[Item]) -> list[str]:
    return [f"{'User' if role == 'user' else 'Assistant'}: {text}" for role, text, _ in items]


def _agents_block(conn: sqlite3.Connection, threads: list[sqlite3.Row]) -> str:
    """What became of the agents one reply started. Their briefs exist but are left out, and
    the block says so: without that, models claim they never gave the agent a detail."""
    parts = []
    for t in sorted(threads, key=lambda t: t["id"]):
        asked = f"An agent was asked: {t['agent_title'].rstrip('.')}."
        if t["agent_state"] == "done":
            parts.append(f"{asked} It answered: {t['summary']}")
        elif t["agent_state"] == "stopped":
            parts.append(f"{asked} It was stopped before it finished, so there is no answer.")
        else:
            error = db.active_path(conn, t["conversation_id"], t["id"])[-1]["error"]
            parts.append(f"{asked} It failed, so there is no answer. The error: {error}")
    parts.append("(Each agent was given fuller instructions than its title. They exist but aren't "
                 "shown here, so don't claim to know what an agent was or wasn't told.)")
    return "\n\n".join(parts)


def _fold_block(conn: sqlite3.Connection, thread: sqlite3.Row) -> str:
    anchor = db.get_anchor_row(conn, thread["anchor_id"])
    return "\n\n".join([
        f"[The side thread \"{anchor['name']}\", on this passage, was closed here]\n{_quote(anchor['quote'])}",
        "Transcript:",
        *_transcript(_lane(conn, thread["conversation_id"], thread["id"])),
        f"Summary: {thread['summary'] or ''}",
    ])


def _main(conn: sqlite3.Connection, conv_id: int, upto: int | None = None) -> list[Item]:
    """Main-lane items. The latest compaction whose last covered message is on
    the active path replaces everything up to that message (and its folds)."""
    items = _lane(conn, conv_id, None, upto)
    on_path = {m["id"] for m in _path(conn, conv_id, None, upto)}
    for c in conn.execute("SELECT * FROM compactions WHERE conversation_id = ? ORDER BY id DESC",
                          (conv_id,)):
        if c["last_message_id"] not in on_path:
            continue
        covered = [i for i, item in enumerate(items) if item[2] == c["last_message_id"]]
        if not covered:
            continue   # a thread turn cut off before this compaction's point
        summary = ("user", f"[Summary of the earlier conversation]\n{c['summary']}", 0)
        return [summary] + items[covered[-1] + 1:]
    return items


def _open_questions(conn: sqlite3.Connection, conv_id: int) -> str:
    active = {m["id"] for m in db.active_path(conn, conv_id, None)}
    rows = conn.execute(
        "SELECT q.id, q.text, a.message_id FROM question_items q JOIN anchors a ON a.id = q.anchor_id "
        "WHERE a.conversation_id = ? AND q.state = 'open' ORDER BY q.anchor_id, q.idx",
        (conv_id,)).fetchall()
    lines = [f"- [q{r['id']}] {r['text']}" for r in rows if r["message_id"] in active]
    if not lines:
        return ""
    return "\n\nOpen questions in this conversation (id, text):\n" + "\n".join(lines)


def _merge(items: list[Item]) -> list[dict]:
    """Alternating messages: adjacent items from the same role are joined."""
    out: list[dict] = []
    for role, text, _ in items:
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n\n" + text
        else:
            out.append({"role": role, "content": text})
    if out and out[0]["role"] == "assistant":
        out.insert(0, {"role": "user", "content": "(conversation continues)"})
    return out


def _with_map(conn: sqlite3.Connection, conv_id: int, here: int | None, items: list[Item]) -> list[Item]:
    """Put the map just before the latest user message. It is never stored, so next turn that
    message is plain again and a prompt cache breaks there: each turn re-reads the previous user
    message, reply and map, not the whole conversation as a map in the system prompt would make it."""
    text = outline.for_turn(conn, conv_id, here)
    if not text:
        return items
    at = len(items) - 1 if items and items[-1][0] == "user" else len(items)
    return [*items[:at], ("user", text, 0), *items[at:]]


def main_context(conn: sqlite3.Connection, conv_id: int) -> Context:
    db.get_conversation(conn, conv_id)
    items = _with_map(conn, conv_id, None, _main(conn, conv_id))
    return Context(SYSTEM + _open_questions(conn, conv_id), _merge(items))


def _thread_items(conn: sqlite3.Connection, thread: sqlite3.Row, upto: int | None) -> list[Item]:
    """Everything a turn in `thread` sees, with the thread itself cut off
    after message `upto` (None: the whole thread)."""
    anchor, msg = db.lane_of_thread(conn, thread)
    if msg["thread_id"] is None:
        items = _main(conn, thread["conversation_id"], msg["id"])
    else:
        items = _thread_items(conn, db.get_thread_row(conn, msg["thread_id"]), msg["id"])
    where = (f"[Side thread \"{anchor['name']}\", on this passage]\n{_quote(anchor['quote'])}"
             if thread["agent_title"] is None else
             f"[The thread of the agent asked: {thread['agent_title']}. Its instructions come first, "
             "then its answer]")
    items.append(("user", where, 0))
    return items + _lane(conn, thread["conversation_id"], thread["id"], upto)


def thread_context(conn: sqlite3.Connection, thread_id: int) -> Context:
    thread = db.get_thread_row(conn, thread_id)
    items = _with_map(conn, thread["conversation_id"], thread_id, _thread_items(conn, thread, None))
    return Context(SYSTEM + THREAD_SYSTEM, _merge(items))


def summary_request(conn: sqlite3.Connection, thread_id: int) -> Context:
    """The one-shot prompt that summarises a thread when it's marked done."""
    thread = db.get_thread_row(conn, thread_id)
    anchor = db.get_anchor_row(conn, thread["anchor_id"])
    lines = [f"Quoted passage:\n{_quote(anchor['quote'])}", "Thread:",
             *_transcript(_lane(conn, thread["conversation_id"], thread_id))]
    return Context(SUMMARY_SYSTEM, [{"role": "user", "content": "\n\n".join(lines)}])
