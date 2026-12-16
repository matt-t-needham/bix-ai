"""A Pro reply's agents as side threads: their rows, SSE events and log lines.

streaming/cli_stream.py says what the agents do; this stores it (docs/api.md, "Agents").
Everything here is synchronous, like outcome.finish: the stream can be cancelled at any
await, and an agent whose row was written after that would be left "running" for good.
"""
import logging
import sqlite3
from dataclasses import dataclass, field

import db
from outcome import Outcome, finish, payload
from sse import sse
from streaming.events import (
    AgentEnd, AgentEvent, AgentFinished, AgentStarted, AgentUsage, AnyAgentEvent, TextDelta,
)

log = logging.getLogger("router")


@dataclass
class _Running:
    thread_id: int
    message_id: int
    model: str | None = None
    out: Outcome = field(default_factory=Outcome)


class AgentThreads:
    def __init__(self, conv_id: int, reply_id: int, reply: Outcome):
        self.conv_id = conv_id
        self.reply_id = reply_id
        self.reply = reply
        self._running: dict[str, _Running] = {}

    def handle(self, ev: AnyAgentEvent) -> list[str]:
        """Store one event; the SSE chunks to send for it."""
        if isinstance(ev, AgentStarted):
            return [self._start(ev)]
        agent = self._running[ev.agent]
        if isinstance(ev, AgentEvent):
            agent.out.add(ev.event)
            if isinstance(ev.event, TextDelta):
                # Whole blocks, so few writes; a restart then keeps what had arrived.
                db.run_sync(db.save_partial, agent.message_id, agent.out.text)
            named = payload(ev.event)
            return [sse("agent_event", {"thread_id": agent.thread_id, "message_id": agent.message_id,
                                        "event": named[0], "data": named[1]})] if named else []
        if isinstance(ev, AgentUsage):
            agent.out.add(ev.usage)
            agent.model = ev.model or agent.model
            return []
        return [self._finish(ev)]

    def end_all(self, state: AgentEnd, why: str) -> list[str]:
        """The reply is over, so whatever still runs is too. Does nothing the second time."""
        chunks = []
        for key in list(self._running):
            try:
                chunks.append(self._finish(AgentFinished(key, state, "", why)))
            except Exception:
                # The other agents and the reply itself still have to be stored.
                log.exception("storing an agent's end FAILED conv=%s", self.conv_id)
        return chunks

    def _start(self, ev: AgentStarted) -> str:
        if ev.parent is None:
            message_id, text = self.reply_id, self.reply.text
        else:
            parent = self._running[ev.parent]
            message_id, text = parent.message_id, parent.out.text
        started = db.run_sync(db.start_agent, reply_id=message_id, reply_text=text, title=ev.title,
                              title_line=ev.title_line, brief=ev.brief)
        self._running[ev.agent] = _Running(started["thread"]["id"], started["messages"][1]["id"])
        return sse("agent_started", started)

    def _finish(self, ev: AgentFinished) -> str:
        agent = self._running.pop(ev.agent)
        if ev.state != "done":
            agent.out.error = " ".join(ev.error.split())[:500]
        finish(agent.out, kind="agent", conv_id=self.conv_id, thread_id=agent.thread_id,
               message_id=agent.message_id, mode="pro", model=agent.model)
        db.run_sync(db.finish_agent, agent.thread_id, ev.state, ev.answer or None)
        return sse("agent_finished", db.run_sync(_stored, agent))


def _stored(conn: sqlite3.Connection, agent: _Running) -> dict:
    return {"thread": db.thread_dict(db.get_thread_row(conn, agent.thread_id)),
            "message": db.get_message(conn, agent.message_id)}
