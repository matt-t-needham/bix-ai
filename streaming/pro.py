"""Pro mode: Claude via the `claude` CLI on the subscription.

One `claude -p` subprocess per turn, stateless: the app assembles the whole
context (context.py) and sends it fresh, because threads change what each
turn should see. No --resume, no saved session. The prompt goes in on stdin
(a single argv string is capped at 128 KB on Linux), output comes back as
stream-json, and the CLI runs its own tool loop: app tools reach it through
bix_mcp.py with a per-run token (apptools.open_run). Built-in tools are off.

Events out are the same as every other provider's. The subprocess is always
reaped: on a client disconnect the generator closes and `finally` terminates
it (kill after 5 s).
"""
import asyncio
import json
import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path

import apptools
import config
import db
from streaming.events import (
    Event, ProviderError, TextDelta, ThinkingDelta, ToolCall, ToolResult, ToolSpec, TurnEnd, Usage,
)

log = logging.getLogger("router")

MCP_SCRIPT = Path(__file__).resolve().parent.parent / "bix_mcp.py"
# Keys the CLI must not see: without ANTHROPIC_API_KEY it bills the subscription.
_STRIPPED_ENV = ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY")
REAP_TIMEOUT_S = 5.0   # SIGTERM grace before SIGKILL


def is_quota(text: str) -> bool:
    lower = text.lower()
    return any(s in lower for s in ("quota", "rate limit", "usage limit", "529"))


def _text_of(content: object) -> str:
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content
                         if isinstance(b, dict) and b.get("type") == "text")
    return str(content or "")


def build_prompt(messages: list[dict]) -> str:
    """The assembled context as one prompt: earlier turns as a transcript,
    then the message to answer. Nothing is truncated."""
    *history, last = messages
    parts = []
    if history:
        parts.append("Conversation so far:")
        for m in history:
            parts.append(f"{'User' if m['role'] == 'user' else 'Assistant'}: {_text_of(m['content'])}")
        parts += ["", "Current message:"]
    parts.append(_text_of(last["content"]))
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
               "--include-partial-messages", "--no-session-persistence", "--tools", "",
               "--system-prompt", system, "--model", model]
        if token:
            cmd += ["--mcp-config", mcp_config(token), "--strict-mcp-config",
                    "--allowedTools", "mcp__bix__*"]
        return cmd

    async def stream(self, messages: list[dict], *, model: str, system: str,
                     tools: list[ToolSpec], max_tokens: int) -> AsyncIterator[Event]:
        # `tools` reach the CLI through MCP, not here; max_tokens isn't a CLI option.
        token = apptools.open_run(self.run) if self.run else ""
        try:
            async for ev in self._run(build_prompt(messages), model, system, token):
                yield ev
        finally:
            if token:
                apptools.close_run(token)

    async def _run(self, prompt: str, model: str, system: str, token: str) -> AsyncIterator[Event]:
        env = {k: v for k, v in os.environ.items() if k not in _STRIPPED_ENV}
        settings = await db.run(db.get_settings)
        env["CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS"] = str(settings["max_agents"])
        try:
            proc = await self.spawn(
                *self.command(model, system, token),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, env=env,
                limit=2**22)  # 4 MB lines: one stream-json event can be large
        except FileNotFoundError:
            log.error("pro: the claude CLI was not found (CLAUDE_BIN=%s)", config.CLAUDE_BIN)
            yield ProviderError(f"Pro mode is unavailable: the claude CLI isn't installed here "
                                f"({config.CLAUDE_BIN}).")
            return
        stderr_task = asyncio.ensure_future(proc.stderr.read())
        text_parts: list[str] = []
        partial_text = partial_thinking = False
        usage: Usage | None = None
        summed_in = summed_out = 0
        try:
            proc.stdin.write(prompt.encode())
            await proc.stdin.drain()
            proc.stdin.close()
            async for raw in proc.stdout:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    log.warning("pro: non-JSON stdout line skipped: %r", line[:200])
                    continue
                etype = event.get("type")
                if etype == "stream_event":
                    inner = event.get("event") or {}
                    delta = inner.get("delta") or {}
                    if inner.get("type") == "content_block_delta":
                        if delta.get("type") == "text_delta" and delta.get("text"):
                            partial_text = True
                            text_parts.append(delta["text"])
                            yield TextDelta(delta["text"])
                        elif delta.get("type") == "thinking_delta" and delta.get("thinking"):
                            partial_thinking = True
                            yield ThinkingDelta(delta["thinking"])
                elif etype == "assistant":
                    msg = event.get("message") or {}
                    u = msg.get("usage") or {}
                    summed_in += int(u.get("input_tokens") or 0)
                    summed_out += int(u.get("output_tokens") or 0)
                    for block in msg.get("content") or []:
                        btype = block.get("type")
                        # Whole blocks repeat what partial deltas already streamed.
                        if btype == "text" and block.get("text") and not partial_text:
                            text_parts.append(block["text"])
                            yield TextDelta(block["text"])
                        elif btype == "thinking" and block.get("thinking") and not partial_thinking:
                            yield ThinkingDelta(block["thinking"])
                        elif btype == "tool_use":
                            yield ToolCall(block.get("id", ""), block.get("name", ""),
                                           block.get("input") or {})
                    partial_text = partial_thinking = False
                elif etype == "user":
                    for block in (event.get("message") or {}).get("content") or []:
                        if isinstance(block, dict) and block.get("type") == "tool_result":
                            yield ToolResult(block.get("tool_use_id", ""),
                                             _text_of(block.get("content")),
                                             bool(block.get("is_error")))
                elif etype == "result":
                    if event.get("is_error"):
                        err = _result_error(event)
                        log.error("pro result error model=%s err=%s", model, err[:500])
                        yield ProviderError(err, quota=is_quota(err))
                        return
                    u = event.get("usage") or {}
                    if u:
                        usage = Usage(sum(int(u.get(k) or 0) for k in (
                            "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")),
                            int(u.get("output_tokens") or 0), estimated=False)
            await proc.wait()
            err_text = (await stderr_task).decode("utf-8", errors="replace").strip()
            if proc.returncode != 0:
                log.error("pro subprocess exit=%d stderr=%r", proc.returncode, err_text[:500])
                yield ProviderError(err_text or f"claude exited {proc.returncode}",
                                    quota=is_quota(err_text))
                return
            if not text_parts and usage is None and summed_out == 0:
                log.error("pro subprocess produced no output stderr=%r", err_text[:500])
                yield ProviderError(err_text or "claude produced no output", quota=is_quota(err_text))
                return
            yield usage or Usage(summed_in, summed_out, estimated=False)
            yield TurnEnd(stop="end", assistant={"role": "assistant", "content": "".join(text_parts)})
        finally:
            await _reap(proc)
            if not stderr_task.done():
                stderr_task.cancel()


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
