"""The map of a conversation: its branches, and the user's notes and bookmarks, each with its
unique name, what it was made on and where that came from.

One provider for everything that has to know a conversation's shape: context.py puts the map in
every turn, and protools.py's list_threads shows it with the numbers read_thread takes.

The map covers the whole conversation, wherever the turn is. That is on purpose: a side thread
doesn't get later main messages, but it does hear what else there is, by name and quote, even
when that was made on a main message after its anchor. What it never
holds: an agent's brief; in a turn's map, an agent's answer or what was said last in the threads
the turn is inside (context.py decides who sees those). This module only reads rows.
"""
import sqlite3
from dataclasses import dataclass, field

import db

LINE_MAX = 200
NOTE_MAX = 2_000
MAP_MAX = 16_000   # characters, about 4k tokens: a local model has to read it on every turn


@dataclass
class Item:
    """One thread, note or bookmark, with whatever was made inside it."""
    kind: str                    # thread, agent, note or bookmark
    name: str
    quote: str
    source: str                  # where the quote is, in words
    replaced: bool               # it's on a version of a message the user has since replaced
    thread_id: int | None = None
    state: str = ""
    note: str = ""
    summary: str = ""            # a closed thread's summary, an agent's answer
    latest: list[tuple[str, str]] = field(default_factory=list)   # an open thread's last exchange
    inside: list["Item"] = field(default_factory=list)


def clip(text: str, limit: int = LINE_MAX) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _source(msg: sqlite3.Row, parent: sqlite3.Row | None, in_agent: bool) -> str:
    if in_agent:   # never what the agent was told
        return "the agent's answer" if msg["role"] == "assistant" else "the instructions the agent was given"
    if msg["role"] == "user":
        return "the user's message"
    return f'the reply to "{clip(parent["content"], 120)}"' if parent is not None else "a reply"


def thread_state(thread: sqlite3.Row, path: list[sqlite3.Row]) -> str:
    if thread["agent_title"] is None:
        return "closed" if thread["status"] == "done" else "open"
    if thread["agent_state"] != "failed":
        return thread["agent_state"]
    return f"failed: {path[-1]['error']}"


def build(conn: sqlite3.Connection, conv_id: int) -> list[Item]:
    """What hangs off the main thread, in reading order, nested."""
    threads = {t["anchor_id"]: t for t in conn.execute(
        "SELECT * FROM threads WHERE conversation_id = ?", (conv_id,))}
    messages = {m["id"]: m for m in conn.execute(
        "SELECT * FROM messages WHERE conversation_id = ?", (conv_id,))}
    lanes: dict[int | None, list[sqlite3.Row]] = {}
    for a in conn.execute("SELECT * FROM anchors WHERE conversation_id = ? AND kind != 'questions' "
                          "ORDER BY message_id, start_offset, id", (conv_id,)):
        lanes.setdefault(messages[a["message_id"]]["thread_id"], []).append(a)

    def lane(thread: sqlite3.Row | None, path: list[sqlite3.Row]) -> list[Item]:
        on_path = {m["id"] for m in path}
        in_agent = thread is not None and thread["agent_title"] is not None
        items = []
        for a in lanes.get(None if thread is None else thread["id"], []):
            msg = messages[a["message_id"]]
            item = Item(kind=a["kind"], name=a["name"], quote=a["quote"], note=a["body"] or "",
                        source=_source(msg, messages.get(msg["parent_id"]), in_agent),
                        replaced=a["message_id"] not in on_path)
            t = threads.get(a["id"])
            if t is not None:
                inner = db.active_path(conn, conv_id, t["id"])
                item.kind = "thread" if t["agent_title"] is None else "agent"
                item.thread_id, item.summary = t["id"], t["summary"] or ""
                item.state = thread_state(t, inner)
                if item.state == "open":
                    said = [m for m in inner if m["status"] == "complete" and m["content"]]
                    item.latest = [("The user" if m["role"] == "user" else "The assistant", m["content"])
                                   for m in said[-2:]]
                item.inside = lane(t, inner)
            items.append(item)
        return items

    return lane(None, db.active_path(conn, conv_id, None))


def _way_to(items: list[Item], here: int | None) -> list[int]:
    """The ids of thread `here` and the threads it is inside, outermost first."""
    for item in items:
        if item.thread_id is None or here is None:
            continue
        rest = [] if item.thread_id == here else _way_to(item.inside, here)
        if rest or item.thread_id == here:
            return [item.thread_id, *rest]
    return []


def _headline(item: Item, way: list[int], numbers: bool) -> str:
    about = [item.state] if item.state else []
    if item.thread_id is not None and item.thread_id in way[-1:]:
        about.append("you are replying here")
    if item.replaced:
        about.append("on a message the user has since replaced")
    number = f"thread {item.thread_id}: " if numbers and item.thread_id is not None else ""
    return f'{number}{item.kind.capitalize()} "{item.name}"' + (f" ({'; '.join(about)})" if about else "")


def _details(item: Item, way: list[int], numbers: bool, note_max: int) -> list[str]:
    out = []
    if item.kind != "agent":   # an agent's quote is only its title
        out.append(f'Made on "{clip(item.quote)}", in {item.source}')
    if item.kind == "note":
        text = item.note.strip()
        cut = f" [cut here: {len(text) - note_max} more characters]" if len(text) > note_max else ""
        out.append(f"The note says: {text[:note_max]}{cut}" if text else "Nothing written in it yet")
    if item.thread_id is not None and item.thread_id not in way:
        if item.summary and (item.kind == "thread" or numbers):
            out.append(f"{'Summary' if item.kind == 'thread' else 'Its answer'}: {clip(item.summary)}")
        out += [f"{who} last said: {clip(text)}" for who, text in item.latest]
    return out


def _lines(items: list[Item], way: list[int], numbers: bool, note_max: int | None,
           depth: int = 0) -> list[str]:
    """One entry per item; note_max None leaves the headlines only."""
    pad = "  " * depth
    out = []
    for item in items:
        entry = [_headline(item, way, numbers)]
        if note_max is not None:
            entry += _details(item, way, numbers, note_max)
        text = "\n".join(entry).replace("\n", f"\n{pad}  ")
        out += [f"{pad}- {text}", *_lines(item.inside, way, numbers, note_max, depth + 1)]
    return out


def render(items: list[Item], *, here: int | None = None, numbers: bool = False) -> str:
    """The map as text, at most MAP_MAX long. When it's too long the notes are shortened, then
    only the names are kept, then the end is cut; it always says what was left out."""
    way = _way_to(items, here)
    for note_max, left_out in ((NOTE_MAX, ""), (LINE_MAX, "(Long notes are shortened.)"),
                               (None, "(Too much to show in full: names only.)")):
        entries = _lines(items, way, numbers, note_max)
        text = "\n".join([*entries, left_out] if left_out else entries)
        if len(text) <= MAP_MAX:
            return text
    kept, size = [], 0
    for entry in entries:
        size += len(entry) + 1
        if size > MAP_MAX:
            break
        kept.append(entry)
    return "\n".join([*kept, f"(Names only, and {len(entries) - len(kept)} more aren't shown.)"])


def for_turn(conn: sqlite3.Connection, conv_id: int, here: int | None) -> str:
    """The block a turn in thread `here` (None: the main thread) gets, or "" when there is
    nothing in the conversation besides that thread."""
    items = build(conn, conv_id)
    alone = here is not None and len(items) == 1 and items[0].thread_id == here and not items[0].inside
    if not items or alone:
        return ""
    main = db.MAIN_NAME + (" (you are replying here)" if here is None else "")
    return (f"[Map of this conversation, from the app, as it is now]\n{main}\n{render(items, here=here)}\n"
            "[End of the map. The user's message follows.]")
