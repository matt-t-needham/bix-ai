"""Matt's shared bix tools, run by a host service (bix-infra mcp/toold.py) over a Unix socket.

ai.Bix loads no tool code. It lists the tools fresh for each turn (cached a few seconds) and
forwards every call to one of them. The service enforces the switches on mcp.bix.computer and
writes the usage line, so neither happens here: capgate.py gates and logs ai.Bix's own tools only.

Wire protocol v1: one connection per request, one line of UTF-8 JSON each way.
  {"v":1,"op":"list"}
    -> {"v":1,"tools":[{"id","name","kind","description","input_schema"}]}
  {"v":1,"op":"call","name":str,"args":object}
    -> {"v":1,"result":"ok"|"refused"|"error"|"bad_input"|"unavailable","text":str}

Fails safe: with the socket unset or unreachable, or a reply that makes no sense, no shared tool
is offered and a call is a tool error, never a result. ERROR is logged when that starts (or its
reason changes), not per turn; INFO when the service answers again. Chat and ai.Bix's own tools
carry on.
"""
import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable, Collection

import capgate
import config
import protools
from apptools import CallResult, Result
from streaming.events import ToolSpec

log = logging.getLogger("router")

VERSION = 1
MAX_REPLY_BYTES = 256 * 1024
LIST_TIMEOUT = 3.0
CALL_TIMEOUT = 60.0     # some sources are slow
CACHE_SECONDS = 3.0
_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")   # a tool name every provider accepts
_RESULTS: dict[str, Result] = {"ok": "ok", "refused": "refused", "error": "error",
                               "bad_input": "bad_input", "unavailable": "unavailable"}


class Unavailable(Exception):
    """The service couldn't be reached, or its reply made no sense."""


_down: str | None = None                          # why the service is unusable; None if it answered
_cache: tuple[float, list[ToolSpec]] | None = None   # (monotonic time, tools) of the last listing
_skips: set[str] = set()                          # the last listing's skipped entries, logged once


def _went_down(reason: str) -> None:
    global _down
    if reason != _down:
        log.error("shared bix tools FAILED: %s; none offered", reason)
    _down = reason


def _came_up() -> None:
    global _down
    if _down is not None:
        log.info("shared bix tools reachable again")
    _down = None


async def _request(msg: dict, timeout: float) -> dict:
    """One request, one reply: the reply's JSON object, or Unavailable."""
    path = config.BIX_TOOLD_SOCKET
    if not path:
        raise Unavailable("BIX_TOOLD_SOCKET unset")
    payload = json.dumps(msg, ensure_ascii=False).encode() + b"\n"
    try:
        async with asyncio.timeout(timeout):
            reader, writer = await asyncio.open_unix_connection(path, limit=MAX_REPLY_BYTES)
            try:
                writer.write(payload)
                await writer.drain()
                line = await reader.readline()
            finally:
                writer.close()
    except TimeoutError:
        raise Unavailable(f"no reply within {timeout:g} s") from None
    except ValueError:
        # StreamReader.readline's error for a line over the limit.
        raise Unavailable(f"reply over {MAX_REPLY_BYTES // 1024} KiB") from None
    except OSError as e:
        raise Unavailable(f"can't reach {path} ({e.strerror or type(e).__name__})") from None
    if not line.endswith(b"\n"):
        raise Unavailable("reply cut short")
    try:
        reply = json.loads(line)
    except ValueError:   # JSONDecodeError and UnicodeDecodeError both
        raise Unavailable("reply isn't JSON") from None
    if not isinstance(reply, dict) or reply.get("v") != VERSION:
        raise Unavailable(f"reply isn't protocol v{VERSION}")
    return reply


def _entry(e: object) -> ToolSpec | str:
    """A listed tool as a spec, or what's wrong with it."""
    if not isinstance(e, dict):
        return "not an object"
    tid, name, description, schema = e.get("id"), e.get("name"), e.get("description"), e.get("input_schema")
    if not isinstance(tid, str) or not tid:
        return "no id"
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        return f"{tid} has an unusable name {name!r}"
    if not isinstance(description, str) or not isinstance(schema, dict) or schema.get("type") != "object":
        return f"{tid} has no description or object input_schema"
    if name in protools.OWN_NAMES:
        return f"{tid} is named {name}, which ai.Bix already has"
    return ToolSpec(name, description, schema)


def _listing(reply: dict) -> list[ToolSpec]:
    global _skips
    entries = reply.get("tools")
    if not isinstance(entries, list):
        raise Unavailable("list reply has no tools list")
    tools: list[ToolSpec] = []
    skips: list[str] = []
    for i, e in enumerate(entries):
        got = _entry(e)
        if isinstance(got, str):
            skips.append(f"entry {i}: {got}")
        elif got.name in {t.name for t in tools}:
            skips.append(f"entry {i}: a second tool named {got.name}")
        else:
            tools.append(got)
    for skip in skips:
        if skip not in _skips:
            log.error("shared bix tool ERROR: %s; skipped", skip)
    _skips = set(skips)
    return tools


async def offer() -> list[ToolSpec]:
    """The shared tools to offer a turn now: [] while the service is unusable."""
    global _cache
    now = time.monotonic()
    if _cache is not None and now - _cache[0] < CACHE_SECONDS:
        return _cache[1]
    try:
        tools = _listing(await _request({"v": VERSION, "op": "list"}, LIST_TIMEOUT))
    except Unavailable as e:
        _cache = None
        _went_down(str(e))
        return []
    _came_up()
    _cache = (now, tools)
    return tools


async def call(name: str, args: dict) -> CallResult:
    """Forward one call. The service's own verdict comes back as is; a service that can't be
    reached, or a reply that makes no sense, is a tool error."""
    try:
        reply = await _request({"v": VERSION, "op": "call", "name": name, "args": args}, CALL_TIMEOUT)
        result, text = reply.get("result"), reply.get("text")
        if not isinstance(result, str) or result not in _RESULTS or not isinstance(text, str):
            raise Unavailable("call reply has no valid result and text")
    except Unavailable as e:
        _went_down(str(e))
        return CallResult(f"The bix tool service is unavailable ({e}); {name} gave no result.",
                          "unavailable")
    _came_up()
    return CallResult(text or f"{name}: {result}", _RESULTS[result])


async def execute(name: str, args: dict, offered: Collection[str],
                  builtin: Callable[[str, dict], Awaitable[CallResult]]) -> CallResult:
    """Run tool `name` for a turn that was offered the shared tools named `offered`: one of
    those goes to the service; anything else to ai.Bix's own tools through the gate, which
    reports an unknown name as one."""
    if name in offered and name not in protools.OWN_NAMES:
        return await call(name, args)
    return await capgate.call(name, args, builtin)
