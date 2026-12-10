"""App tools: the tools the model can call, defined once for every provider.

API, local and OpenRouter turns get TOOLS through the provider interface and
the tool loop runs them via `execute`. Pro turns run their own loop inside
the `claude` CLI, which reaches the same tools through bix_mcp.py: a stdio
MCP server that forwards tools/list and tools/call to this app's
/internal/mcp/* routes with a per-run token (open_run/close_run). The token
names the conversation and lane the run belongs to, so a tool acts on the
right one and nothing else.

Phase 1 exposes no tools; phase 2 adds mark_question_answered here.
"""
import logging
import secrets
from dataclasses import dataclass

from streaming.events import ToolSpec

log = logging.getLogger("router")

TOOLS: list[ToolSpec] = []


@dataclass(frozen=True)
class RunContext:
    conversation_id: int
    thread_id: int | None
    message_id: int   # the reply being written


_runs: dict[str, RunContext] = {}


def open_run(ctx: RunContext) -> str:
    token = secrets.token_urlsafe(32)
    _runs[token] = ctx
    return token


def close_run(token: str) -> None:
    _runs.pop(token, None)


def run_context(token: str) -> RunContext | None:
    return _runs.get(token) if token else None


def mcp_tool_list() -> list[dict]:
    return [{"name": t.name, "description": t.description, "inputSchema": t.input_schema}
            for t in TOOLS]


async def execute(ctx: RunContext, name: str, args: dict) -> tuple[str, bool]:
    """Run one tool for a run; (text, is_error)."""
    log.warning("unknown tool called name=%s conv=%d", name, ctx.conversation_id)
    return f"Unknown tool: {name}", True
