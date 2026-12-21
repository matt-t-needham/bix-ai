"""App tools: the tools the model can call in any mode, defined once for every provider.

API, local and OpenRouter turns get TOOLS through the provider interface and
the tool loop runs them via `execute`. Pro turns run their own loop inside
the `claude` CLI, which reaches the same tools, and the Pro-only ones in
protools.py, through bix_mcp.py: a stdio MCP server that forwards tools/list
and tools/call to this app's /internal/mcp/* routes with a per-run token
(open_run/close_run). The token names the conversation and lane the run belongs
to, so a tool acts on the right one and nothing else.

There are none for every mode yet; phase 2 adds mark_question_answered here.
"""
import logging
import secrets
from dataclasses import dataclass
from typing import Literal

from streaming.events import ToolSpec

log = logging.getLogger("router")

# A tool's kind in bix-infra/capabilities.toml: what the switches on mcp.bix.computer decide by.
Kind = Literal["read", "act", "sudo"]


@dataclass(frozen=True)
class Tool:
    """A tool ai.Bix exposes. The kind is required, so no tool can skip the
    capabilities check (capgate.py)."""
    spec: ToolSpec
    kind: Kind


DEFINED: list[Tool] = []
TOOLS: list[ToolSpec] = [t.spec for t in DEFINED]


@dataclass(frozen=True)
class RunContext:
    conversation_id: int
    thread_id: int | None
    message_id: int       # the reply being written
    model: str = ""       # these two are known once a Pro run starts
    max_agents: int = 0


_runs: dict[str, RunContext] = {}


def open_run(ctx: RunContext) -> str:
    token = secrets.token_urlsafe(32)
    _runs[token] = ctx
    return token


def close_run(token: str) -> None:
    _runs.pop(token, None)


def run_context(token: str) -> RunContext | None:
    return _runs.get(token) if token else None


async def execute(ctx: RunContext, name: str, args: dict) -> tuple[str, bool]:
    """Run one tool for a run; (text, is_error)."""
    log.warning("unknown tool called name=%s conv=%d", name, ctx.conversation_id)
    return f"Unknown tool: {name}", True
