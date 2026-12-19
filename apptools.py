"""App tools: the tools the model can call in any mode, defined once for every provider.

API, local and OpenRouter turns get them through the provider interface and
the tool loop runs them via `execute`. Pro turns run their own loop inside
the `claude` CLI, which reaches the same tools, and the Pro-only ones in
protools.py, through bix_mcp.py: a stdio MCP server that forwards tools/list
and tools/call to this app's /internal/mcp/* routes with a per-run token
(open_run/close_run). The token names the conversation and lane the run belongs
to, so a tool acts on the right one and nothing else.

A run is only offered a tool it can use (tools_for): mark_question_answered needs an
open question.
"""
import logging
import secrets
from dataclasses import dataclass

import db
from streaming.events import ToolSpec

log = logging.getLogger("router")

MARK_ANSWERED = ToolSpec(
    "mark_question_answered",
    "Mark one of the open questions as answered by the user's latest message.",
    {"type": "object", "required": ["id"], "additionalProperties": False,
     "properties": {"id": {"type": "integer", "description": "from the list of open questions"}}})


@dataclass(frozen=True)
class RunContext:
    conversation_id: int
    thread_id: int | None
    message_id: int       # the reply being written
    model: str = ""       # these two are known once a Pro run starts
    max_agents: int = 0
    questions: frozenset[int] = frozenset()   # the open ones it was shown: all it may mark


_runs: dict[str, RunContext] = {}


def open_run(ctx: RunContext) -> str:
    token = secrets.token_urlsafe(32)
    _runs[token] = ctx
    return token


def close_run(token: str) -> None:
    _runs.pop(token, None)


def run_context(token: str) -> RunContext | None:
    return _runs.get(token) if token else None


def tools_for(run: RunContext) -> list[ToolSpec]:
    return [MARK_ANSWERED] if run.questions else []


async def execute(run: RunContext, name: str, args: dict) -> tuple[str, bool]:
    """Run one tool for a run; (text, is_error)."""
    if name != MARK_ANSWERED.name:
        log.warning("unknown tool called name=%s conv=%d", name, run.conversation_id)
        return f"Unknown tool: {name}", True
    item = args.get("id")
    if not isinstance(item, int) or isinstance(item, bool) or item not in run.questions:
        ids = ", ".join(map(str, sorted(run.questions))) or "none"
        return f"`id` must be the id of an open question, as a whole number. Open: {ids}.", True
    await db.run(db.model_answered, item, run.message_id)
    return f"Question {item} is marked answered.", False
