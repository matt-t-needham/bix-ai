"""App tools: the tools the model can call in any mode, defined once for every provider.

API, local and OpenRouter turns get TOOLS through the provider interface and
the tool loop runs them via `execute`. Pro turns run their own loop inside
the `claude` CLI, which reaches the same tools, and the Pro-only ones in
protools.py, through bix_mcp.py: a stdio MCP server that forwards tools/list
and tools/call to this app's /internal/mcp/* routes with a per-run token
(open_run/close_run). The token names the conversation and lane the run belongs
to, so a tool acts on the right one and nothing else.

ai.Bix's own app tools (BUILTIN) are none yet; phase 2 adds mark_question_answered here.
Matt's shared bix tools aren't defined here: a host service runs them, and sharedtools.py
lists them fresh for each turn and forwards their calls.
"""
import logging
import secrets
from dataclasses import dataclass
from typing import Literal

from streaming.events import ToolSpec

log = logging.getLogger("router")

# A tool's kind in bix-infra/capabilities.toml: what the switches on mcp.bix.computer decide by.
Kind = Literal["read", "act", "sudo"]


# How a call came out, as bix-infra's usage line names it.
Result = Literal["ok", "refused", "error", "bad_input", "unavailable"]


@dataclass(frozen=True)
class Tool:
    """One of ai.Bix's own tools. The kind is required, so none can skip the
    capabilities check (capgate.py). Its id in capabilities.toml is ai-router.<name>."""
    spec: ToolSpec
    kind: Kind

    @property
    def id(self) -> str:
        return f"ai-router.{self.spec.name}"


@dataclass(frozen=True)
class CallResult:
    text: str
    result: Result = "ok"

    @property
    def is_error(self) -> bool:
        return self.result != "ok"


BUILTIN: list[Tool] = []


def specs() -> list[ToolSpec]:
    return [t.spec for t in BUILTIN]


@dataclass(frozen=True)
class RunContext:
    conversation_id: int
    thread_id: int | None
    message_id: int       # the reply being written
    model: str = ""       # these two are known once a Pro run starts
    max_agents: int = 0


_runs: dict[str, RunContext] = {}
_shared_offered: dict[RunContext, list[ToolSpec]] = {}   # what each open run last listed


def open_run(ctx: RunContext) -> str:
    token = secrets.token_urlsafe(32)
    _runs[token] = ctx
    return token


def close_run(token: str) -> None:
    ctx = _runs.pop(token, None)
    if ctx is not None:
        _shared_offered.pop(ctx, None)


def run_context(token: str) -> RunContext | None:
    return _runs.get(token) if token else None


def set_shared_offered(ctx: RunContext, tools: list[ToolSpec]) -> None:
    """The shared tools an open (Pro) run was just listed; only those may be called."""
    if ctx in _runs.values():
        _shared_offered[ctx] = tools


def shared_offered(ctx: RunContext) -> list[ToolSpec]:
    return _shared_offered.get(ctx, [])


async def execute(ctx: RunContext, name: str, args: dict) -> CallResult:
    """Run one of ai.Bix's own app tools for a run (none yet)."""
    log.warning("unknown tool called name=%s conv=%d", name, ctx.conversation_id)
    return CallResult(f"Unknown tool: {name}", "error")
