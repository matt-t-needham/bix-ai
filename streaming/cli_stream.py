"""The `claude` CLI's stream-json as typed events (docs/api.md, "Agents").

The CLI mixes everything into one stream. Each piece goes to the lane it belongs to:

- The reply itself (`parent_tool_use_id` null): text arrives as deltas.
- An agent (`parent_tool_use_id` is the tool_use id that started it): whole blocks. It becomes
  a thread when the CLI reports `task_started`, not when the model asks for it, because the
  CLI can refuse a start (too many at once).
- A `web-fetch` agent: the CLI's way of reading one page. It isn't a thread; it shows as a
  status on the lane it works for, and its tokens count there.

Each text block is a paragraph of its own. So is an agent's title line, and the line waits
until the reply's open text block has ended, so it never lands in the middle of a sentence.
"""
import json
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from streaming.events import (
    AgentEvent, AgentFinished, AgentStarted, AgentUsage, Event, Status, TextDelta, ThinkingDelta,
    Usage,
)

log = logging.getLogger("router")

LOOKUP_AGENT = "web-fetch"
TITLE_MAX = 80
_AGENT_TOOLS = ("Agent", "Task")   # the CLI uses both names
_INPUT_KEYS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
_END_STATES = {"completed": "done", "stopped": "stopped", "killed": "stopped"}   # others: failed


def _one_line(text: str, limit: int = TITLE_MAX) -> str:
    text = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def plain_title(description: object) -> str:
    return _one_line(str(description or "")) or "Untitled agent"


def title_source(title: str) -> str:
    """A plain one-line title as Markdown source that reads as exactly that text. An address in
    it still becomes a link (GFM does that whatever is escaped), but to just what it shows."""
    text = re.sub(r"([\\`*_\[\]<~|])", r"\\\1", title)
    text = re.sub(r"&(?=#?\w+;)", r"\\&", text)                    # character references
    text = re.sub(r"(?i)(https?|ftp)(?=://)|\b(www)(?=\.)", r"\g<0>\\", text)   # GFM autolinks
    text = re.sub(r"(?<=\w)@(?=\w)", r"\\@", text)
    text = re.sub(r"^([#>+=-])", r"\\\1", text)                    # block markers
    return re.sub(r"^(\d{1,9})([.)])(?=\s|$)", r"\1\\\2", text)


def text_of(content: object) -> str:
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content
                         if isinstance(b, dict) and b.get("type") == "text")
    return str(content or "")


def _step(name: str, args: dict) -> Status | None:
    """The status line for a web search or page lookup."""
    if name == "WebSearch":
        return Status(_one_line(f"Searching the web for {args.get('query') or 'something'}"))
    if name == "WebFetch":
        try:
            host = urlsplit(str(args.get("url") or "")).hostname
        except ValueError:
            host = None   # the CLI will refuse it too
        return Status(_one_line(f"Looking up {host or 'a page'}"))
    return None


class Tally:
    """Tokens over a lane's messages. The CLI repeats a message once per block, and reports its
    output tokens as they stood when the message began, so output is estimated (chars/4).
    Only an agent's last message gets a real figure, when the agent ends."""

    def __init__(self) -> None:
        self._messages: dict[str, list[int]] = {}   # id -> [input, reported output, characters]

    def add(self, message: dict) -> None:
        usage = message.get("usage") or {}
        row = self._messages.setdefault(str(message.get("id")), [0, 0, 0])
        row[0] = max(row[0], input_tokens(usage))
        row[1] = max(row[1], int(usage.get("output_tokens") or 0))
        for block in message.get("content") or []:
            args = block.get("input")
            row[2] += len(str(block.get("text") or block.get("thinking") or ""))
            row[2] += len(json.dumps(args)) if args else 0

    def end(self, message_id: str, context_tokens: int) -> None:
        """`context_tokens`: the agent's last message, input and output together."""
        row = self._messages.get(message_id)
        if row:
            row[1] = max(row[1], context_tokens - row[0])

    def total(self) -> Usage:
        rows = self._messages.values()
        return Usage(sum(r[0] for r in rows), sum(max(r[1], r[2] // 4) for r in rows),
                     estimated=bool(rows))


def input_tokens(usage: dict) -> int:
    return sum(int(usage.get(k) or 0) for k in _INPUT_KEYS)


@dataclass
class _Lane:
    agent: str | None   # None: the reply itself
    wrote: bool = False
    tally: Tally = field(default_factory=Tally)
    model: str = ""
    answer: str = ""    # an agent's last message: what it hands back
    answer_id: str = ""
    last_id: str = ""   # the message it's on
    error: str = ""     # an API error that ended an agent

    def emit(self, ev: TextDelta | ThinkingDelta | Status) -> Event:
        return ev if self.agent is None else AgentEvent(self.agent, ev)

    def paragraph(self, text: str) -> Event:
        gap = "\n\n" if self.wrote else ""
        self.wrote = True
        return self.emit(TextDelta(gap + text))


class CliStream:
    """Feed it every event; it yields typed ones. `result` is the CLI's last word."""

    def __init__(self) -> None:
        self.reply = _Lane(None)
        self.result: dict | None = None
        self._lanes: dict[str, _Lane] = {}     # running agents, by tool_use id
        self._lookups: dict[str, _Lane] = {}   # web-fetch agents -> the lane they work for
        self._reply_lookups = Tally()
        self._tasks: dict[str, str] = {}       # the CLI's task id -> tool_use id
        self._asked: set[str] = set()          # Agent calls that haven't started yet
        self._partial_text = self._partial_thinking = False   # deltas of the current block seen
        self._new_block = True
        self._in_text = False
        self._held: list[dict] = []            # agent events waiting for the text block to end

    def feed(self, event: dict) -> Iterator[Event]:
        if event.get("parent_tool_use_id") or str(event.get("subtype", "")).startswith("task_"):
            starts = event.get("subtype") == "task_started" and not event.get("parent_task_id")
            if self._held or (starts and self._in_text):
                self._held.append(event)
            else:
                yield from self._agents(event)
            return
        etype = event.get("type")
        inner = event.get("event") or {}
        if etype in ("assistant", "user", "result") or (
                etype == "stream_event" and inner.get("type") != "content_block_delta"):
            yield from self.flush()   # the text block, if one was open, has ended
        if etype == "stream_event":
            yield from self._delta(inner)
        elif etype == "assistant":
            yield from self._reply_message(event.get("message") or {})
        elif etype == "user":
            yield from self._tool_results(event)
        elif etype == "result":
            self.result = event

    def flush(self) -> Iterator[Event]:
        self._in_text = False
        held, self._held = self._held, []
        for event in held:
            yield from self._agents(event)

    def usage(self) -> Usage:
        """The reply's own tokens plus its page lookups'. The CLI's result counts the reply
        alone (its `modelUsage` would add every agent, which are counted on their own)."""
        reported = (self.result or {}).get("usage")
        own = (Usage(input_tokens(reported), int(reported.get("output_tokens") or 0), estimated=False)
               if reported else self.reply.tally.total())
        lookups = self._reply_lookups.total()
        return Usage(own.input_tokens + lookups.input_tokens,
                     own.output_tokens + lookups.output_tokens, own.estimated or lookups.estimated)

    # ── The reply itself ──────────────────────────────────────────────────────

    def _delta(self, inner: dict) -> Iterator[Event]:
        if inner.get("type") == "content_block_start":
            self._new_block = True
            self._in_text = (inner.get("content_block") or {}).get("type") == "text"
        elif inner.get("type") == "content_block_delta":
            delta = inner.get("delta") or {}
            if delta.get("type") == "text_delta" and delta.get("text"):
                self._partial_text = self._in_text = True
                if self._new_block:
                    yield self.reply.paragraph(delta["text"])
                else:
                    yield self.reply.emit(TextDelta(delta["text"]))
                self._new_block = False
            elif delta.get("type") == "thinking_delta" and delta.get("thinking"):
                self._partial_thinking = True
                yield self.reply.emit(ThinkingDelta(delta["thinking"]))

    def _reply_message(self, message: dict) -> Iterator[Event]:
        self.reply.tally.add(message)
        # Whole blocks repeat what partial deltas already streamed.
        yield from self._blocks(self.reply, message, text=not self._partial_text,
                                thinking=not self._partial_thinking)
        self._partial_text = self._partial_thinking = False
        self._new_block = True

    # ── Agents ────────────────────────────────────────────────────────────────

    def _agents(self, event: dict) -> Iterator[Event]:
        if event.get("subtype") == "task_started":
            yield from self._start(event)
        elif event.get("subtype") == "task_notification":
            lane = self._lanes.get(str(event.get("tool_use_id")))
            if lane is not None:
                lane.tally.end(lane.last_id, int((event.get("usage") or {}).get("total_tokens") or 0))
                yield AgentUsage(str(lane.agent), lane.model, lane.tally.total())
            yield from self._finish(str(event.get("tool_use_id")), str(event.get("status")),
                                    str(event.get("summary") or ""))
        elif event.get("type") == "user":
            yield from self._tool_results(event)
        elif event.get("type") == "assistant":
            yield from self._agent_message(event)

    def _start(self, event: dict) -> Iterator[Event]:
        key = str(event.get("tool_use_id"))
        self._asked.discard(key)
        self._tasks[str(event.get("task_id"))] = key
        lane = self._lane(self._tasks.get(str(event.get("parent_task_id")))) or self.reply
        if event.get("subagent_type") == LOOKUP_AGENT:
            self._lookups[key] = lane
            return
        title = plain_title(event.get("description"))
        line = title_source(title)
        yield lane.paragraph(line)
        self._lanes[key] = _Lane(key)
        yield AgentStarted(key, lane.agent, title, line, str(event.get("prompt") or ""))

    def _lane(self, key: str | None) -> _Lane | None:
        return self._lanes.get(key or "") or self._lookups.get(key or "")

    def _agent_message(self, event: dict) -> Iterator[Event]:
        key = str(event.get("parent_tool_use_id"))
        message = event.get("message") or {}
        lane = self._lane(key)
        if lane is None:
            log.warning("pro: output of an agent that isn't running was dropped id=%s", key)
            return
        tally = lane.tally if lane.agent else self._reply_lookups
        tally.add(message)
        if key in self._lookups:
            yield from self._blocks(lane, message, text=False, thinking=False)
        elif event.get("error"):
            lane.error = text_of(message.get("content")) or str(event["error"])
        else:
            lane.last_id = str(message.get("id"))
            lane.model = str(message.get("model") or lane.model)
            text = text_of(message.get("content"))
            if text and lane.answer_id == str(message.get("id")):
                lane.answer += "\n\n" + text
            elif text:
                lane.answer, lane.answer_id = text, str(message.get("id"))
            yield from self._blocks(lane, message, text=True, thinking=True)
        if lane.agent is not None:
            yield AgentUsage(lane.agent, lane.model, lane.tally.total())

    def _finish(self, key: str, status: str, summary: str) -> Iterator[Event]:
        self._lookups.pop(key, None)
        lane = self._lanes.pop(key, None)
        if lane is None:
            return   # a page lookup, or an agent already finished by its tool_result
        state = _END_STATES.get(status, "failed")
        if state == "done" and (lane.error or not lane.answer.strip()):
            state, summary = "failed", "it ended without an answer"
        if state == "done":
            yield AgentFinished(key, "done", lane.answer.strip(), "")
        elif state == "stopped":
            yield AgentFinished(key, "stopped", "", lane.error or "stopped before it finished")
        else:
            yield AgentFinished(key, "failed", "", lane.error or summary or f"it ended as {status}")

    # ── Both ──────────────────────────────────────────────────────────────────

    def _blocks(self, lane: _Lane, message: dict, *, text: bool, thinking: bool) -> Iterator[Event]:
        for block in message.get("content") or []:
            btype = block.get("type")
            if btype == "text" and (block.get("text") or "").strip() and text:
                yield lane.paragraph(block["text"])
            elif btype == "thinking" and block.get("thinking") and thinking:
                yield lane.emit(ThinkingDelta(block["thinking"]))
            elif btype == "tool_use":
                if block.get("name") in _AGENT_TOOLS:
                    self._asked.add(str(block.get("id")))
                step = _step(str(block.get("name")), block.get("input") or {})
                if step:
                    yield lane.emit(step)

    def _tool_results(self, event: dict) -> Iterator[Event]:
        """An Agent call's result: normally after its task_notification, so only a refused start
        or an agent that ended without one has anything left to do."""
        content = (event.get("message") or {}).get("content")
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            key = str(block.get("tool_use_id"))
            if key in self._asked:
                self._asked.discard(key)
                log.warning("pro: an agent wasn't started: %s", text_of(block.get("content"))[:200])
            elif key in self._lanes or key in self._lookups:
                failed = bool(block.get("is_error"))
                yield from self._finish(key, "failed" if failed else "completed",
                                        text_of(block.get("content")) if failed else "")
