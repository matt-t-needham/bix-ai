"""Pro mode: Claude via the `claude` CLI on the subscription.

One `claude -p` subprocess per turn, stateless: the app assembles the whole
context (context.py) and sends it fresh, because threads change what each
turn should see. No --resume, no saved session. The prompt goes in on stdin
(a single argv string is capped at 128 KB on Linux), output comes back as
stream-json (cli_stream.py), and the CLI runs its own tool loop.

A reply (a provider with a run) gets agents, web access (config.PRO_TOOLS) and the app's own
tools (protools.py) through bix_mcp.py with a per-run token. plugin/ adds a skill on when
to start agents, and the hook that keeps WebFetch off the private network: without the
plugin there is no reply. A one-shot summary gets no tools and no plugin.

The subprocess is always reaped: on a client disconnect the generator closes
and `finally` terminates it (kill after 5 s).
"""
import asyncio
import json
import logging
import os
import tempfile
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import TypeVar

import apptools
import config
import db
from streaming.cli_stream import CliStream, text_of
from streaming.events import (
    Event, ProviderError, TextDelta, TimeLimitReached, ToolSpec, TurnEnd,
)

log = logging.getLogger("router")

MCP_SCRIPT = Path(__file__).resolve().parent.parent / "bix_mcp.py"
# Keys the CLI must not see: without ANTHROPIC_API_KEY it bills the subscription.
_STRIPPED_ENV = ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY")
_CLI_ENV = {
    "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",   # the reply waits for its agents
    "CLAUDE_CODE_DISABLE_BUNDLED_SKILLS": "1",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
}
PLUGIN_NAME = "bix-ai"   # in plugin/.claude-plugin/plugin.json
GUARD = config.PRO_PLUGIN_DIR / "hooks" / "public_only.py"
# An empty directory outside the app, so the CLI finds no project or CLAUDE.md. It's a fixed
# one because the CLI keeps a folder of its own for each directory it runs in.
CLI_CWD = Path(tempfile.gettempdir()) / "bix-ai-claude"
REAP_TIMEOUT_S = 5.0   # SIGTERM grace before SIGKILL

# What must be known before the skill is read. The Agent tool's description says the opposite.
AGENTS_SYSTEM = (
    "\n\nThe user wants you to start agents without being asked whenever a request splits into "
    "two or more big, separate jobs. This replaces the Agent tool's advice to wait until the "
    f"user asks. Read the `{PLUGIN_NAME}:agents` skill before you start any, "
    "without mentioning it: the user doesn't need to hear about skills or tools."
)


def is_quota(text: str) -> bool:
    lower = text.lower()
    return any(s in lower for s in ("quota", "rate limit", "usage limit", "529"))


def build_prompt(messages: list[dict]) -> str:
    """The assembled context as one prompt: earlier turns as a transcript,
    then the message to answer. Nothing is truncated."""
    *history, last = messages
    parts = []
    if history:
        parts.append("Conversation so far:")
        for m in history:
            parts.append(f"{'User' if m['role'] == 'user' else 'Assistant'}: {text_of(m['content'])}")
        parts += ["", "Current message:"]
    parts.append(text_of(last["content"]))
    return "\n".join(parts)


def mcp_config(token: str) -> str:
    return json.dumps({"mcpServers": {"bix": {
        "command": "python3", "args": [str(MCP_SCRIPT)],
        "env": {"BIX_RUN_TOKEN": token, "BIX_MCP_URL": config.MCP_INTERNAL_URL},
    }}})


Spawn = Callable[..., Awaitable[asyncio.subprocess.Process]]


class ProProvider:
    name = "pro"

    def __init__(self, run: apptools.RunContext | None = None,
                 spawn: Spawn = asyncio.create_subprocess_exec):
        self.run = run
        self.spawn = spawn   # tests pass a fake subprocess

    def command(self, model: str, system: str, token: str) -> list[str]:
        cmd = [config.CLAUDE_BIN, "-p", "--output-format", "stream-json", "--verbose",
               "--include-partial-messages", "--no-session-persistence", "--model", model]
        if not token:
            return [*cmd, "--tools", "", "--system-prompt", system]
        tools = ",".join(config.PRO_TOOLS)
        return [*cmd, "--tools", tools, "--allowedTools", f"{tools},mcp__bix__*",
                "--mcp-config", mcp_config(token), "--strict-mcp-config", "--setting-sources", "",
                "--plugin-dir", str(config.PRO_PLUGIN_DIR), "--forward-subagent-text",
                "--append-system-prompt", system + AGENTS_SYSTEM]

    async def stream(self, messages: list[dict], *, model: str, system: str,
                     tools: list[ToolSpec], max_tokens: int) -> AsyncIterator[Event]:
        # App tools reach the CLI through MCP, not `tools`; max_tokens isn't a CLI option.
        max_agents = (await db.run(db.get_settings))["max_agents"]
        token = (apptools.open_run(replace(self.run, model=model, max_agents=max_agents))
                 if self.run else "")
        try:
            async for ev in self._run(build_prompt(messages), model, system, token, max_agents):
                yield ev
        finally:
            if token:
                apptools.close_run(token)

    async def _run(self, prompt: str, model: str, system: str, token: str,
                   max_agents: int) -> AsyncIterator[Event]:
        if token and not GUARD.is_file():
            log.error("pro: the plugin is missing (%s)", GUARD)
            yield ProviderError("Pro mode is unavailable: ai.Bix's plugin for the claude CLI is missing.")
            return
        env = {k: v for k, v in os.environ.items() if k not in _STRIPPED_ENV} | _CLI_ENV
        env["CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS"] = str(max_agents)
        CLI_CWD.mkdir(exist_ok=True)
        try:
            proc = await self.spawn(
                *self.command(model, system, token),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, env=env, cwd=CLI_CWD,
                limit=2**22)  # 4 MB lines: one stream-json event can be large
        except FileNotFoundError:
            log.error("pro: the claude CLI was not found (CLAUDE_BIN=%s)", config.CLAUDE_BIN)
            yield ProviderError(f"Pro mode is unavailable: the claude CLI isn't installed here "
                                f"({config.CLAUDE_BIN}).")
            return
        deadline = time.monotonic() + config.PRO_MAX_SECONDS
        stderr_task = asyncio.ensure_future(proc.stderr.read())
        stream = CliStream()
        text: list[str] = []
        try:
            proc.stdin.write(prompt.encode())
            await _by(deadline, proc.stdin.drain())
            proc.stdin.close()
            lines = aiter(proc.stdout)
            while (raw := await _by(deadline, anext(lines, None))) is not None:
                event = _parse(raw)
                if event is None:
                    continue
                if token and event.get("subtype") == "init" and not _plugin_loaded(event):
                    log.error("pro: the CLI didn't load the plugin %s", config.PRO_PLUGIN_DIR)
                    yield ProviderError("Stopped: the claude CLI didn't load ai.Bix's plugin, which "
                                        "keeps page lookups off the private network.")
                    return
                for ev in stream.feed(event):
                    if isinstance(ev, TextDelta):
                        text.append(ev.text)
                    yield ev
                if stream.result and stream.result.get("is_error"):
                    err = _result_error(stream.result)
                    log.error("pro result error model=%s err=%s", model, err[:500])
                    yield ProviderError(err, quota=is_quota(err))
                    return
            for ev in stream.flush():
                yield ev
            await _by(deadline, proc.wait())
            err_text = (await stderr_task).decode("utf-8", errors="replace").strip()
            if proc.returncode != 0:
                log.error("pro subprocess exit=%d stderr=%r", proc.returncode, err_text[:500])
                yield ProviderError(err_text or f"claude exited {proc.returncode}",
                                    quota=is_quota(err_text))
                return
            usage = stream.usage()
            if not text and not (stream.result or {}).get("usage") and usage.output_tokens == 0:
                log.error("pro subprocess produced no output stderr=%r", err_text[:500])
                yield ProviderError(err_text or "claude produced no output", quota=is_quota(err_text))
                return
            yield usage
            yield TurnEnd(stop="end", assistant={"role": "assistant", "content": "".join(text)})
        except TimeoutError:
            log.error("pro: stopped at the time limit model=%s", model)
            yield TimeLimitReached(f"Stopped: the reply ran past the {round(config.PRO_MAX_SECONDS)} s "
                                   "limit.")
        finally:
            await _reap(proc)
            if not stderr_task.done():
                stderr_task.cancel()


T = TypeVar("T")


async def _by(deadline: float, step: Awaitable[T]) -> T:
    """Each step is timed on its own: the stream's consumer may run every step in a new task,
    and one asyncio.timeout() around them all only works within a single task."""
    return await asyncio.wait_for(step, max(deadline - time.monotonic(), 0))


def _parse(raw: bytes) -> dict | None:
    line = raw.decode("utf-8", errors="replace").strip()
    if not line:
        return None
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        event = None
    if not isinstance(event, dict):
        log.warning("pro: non-JSON stdout line skipped: %r", line[:200])
        return None
    return event


def _plugin_loaded(init: dict) -> bool:
    return any(p.get("name") == PLUGIN_NAME for p in init.get("plugins") or [])


def _result_error(event: dict) -> str:
    raw = event.get("error") or event.get("result") or event.get("message")
    if not raw and event.get("errors"):
        raw = "; ".join(str(x) for x in event["errors"])
    if isinstance(raw, dict):
        return str(raw.get("message") or raw.get("error") or raw)
    return str(raw) if raw else "claude returned an error"


async def _reap(proc: asyncio.subprocess.Process) -> None:
    """Stop a still-running CLI: terminate, then kill after 5 s."""
    if proc.returncode is not None:
        return
    log.info("pro subprocess cleanup pid=%s (client gone or stream ended early)", proc.pid)
    try:
        proc.terminate()
        await asyncio.wait_for(proc.wait(), timeout=REAP_TIMEOUT_S)
    except ProcessLookupError:
        return   # it exited between the check and the signal
    except asyncio.TimeoutError:
        log.warning("pro subprocess pid=%s ignored SIGTERM; killing", proc.pid)
        try:
            proc.kill()
        except ProcessLookupError:
            return   # exited just now
        await proc.wait()
