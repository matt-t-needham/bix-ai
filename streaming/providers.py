"""HTTP providers: the Claude Messages API, and the OpenAI-shaped chat
endpoint that both Ollama and OpenRouter speak. Each translates its wire
protocol into the typed events of streaming/events.py.

The OpenAI-shaped provider carries a guardrail layer for local models
(forge-guardrails' rescue_tool_call / ErrorTracker / retry_nudge, not its
WorkflowRunner): a structurally attempted but garbled tool call is rescued,
or retried with a nudge a bounded number of times. A plain text answer is
always accepted at once, and with no tools offered nothing is classified.

Providers take a `client_factory` (an httpx.AsyncClient maker) so tests can
replace the network.
"""
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Callable

import httpx
from forge import ErrorTracker, rescue_tool_call, retry_nudge

import config
from streaming.events import (
    Event, ProviderError, Status, TextDelta, ThinkingDelta, ToolCall, ToolSpec, TurnEnd, Usage,
)

log = logging.getLogger("router")

ClientFactory = Callable[[], httpx.AsyncClient]


def default_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0))


def estimate_tokens(text: str) -> int:
    return max(len(text) // 4, 1)


def _parse_json(raw: str) -> dict | None:
    """Tool arguments as a dict; {} for none; None when malformed."""
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _error_text(body: bytes, status: int) -> str:
    try:
        err = json.loads(body).get("error")
    except (ValueError, AttributeError):
        return f"HTTP {status}"
    if isinstance(err, dict):
        return str(err.get("message") or f"HTTP {status}")
    return str(err) if err else f"HTTP {status}"


# ── Claude Messages API ───────────────────────────────────────────────────────

class AnthropicProvider:
    name = "api"

    def __init__(self, api_key: str, *, client_factory: ClientFactory = default_client,
                 url: str = config.ANTHROPIC_URL):
        self.api_key = api_key
        self.client_factory = client_factory
        self.url = url

    async def stream(self, messages: list[dict], *, model: str, system: str,
                     tools: list[ToolSpec], max_tokens: int) -> AsyncIterator[Event]:
        body: dict = {
            "model": model, "max_tokens": max_tokens, "system": system, "messages": messages,
            "stream": True, "thinking": {"type": "adaptive", "display": "summarized"},
        }
        if tools:
            body["tools"] = [{"name": t.name, "description": t.description,
                              "input_schema": t.input_schema} for t in tools]
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        blocks: dict[int, dict] = {}
        input_tokens = output_tokens = 0
        stop: str | None = None

        async with self.client_factory() as client:
            async with client.stream("POST", self.url, json=body, headers=headers) as r:
                if r.status_code != 200:
                    err = _error_text(await r.aread(), r.status_code)
                    log.error("anthropic request failed status=%d err=%s", r.status_code, err)
                    yield ProviderError(f"Anthropic: {err}")
                    return
                event_type = ""
                async for line in r.aiter_lines():
                    line = line.strip()
                    if line.startswith("event:"):
                        event_type = line[6:].strip()
                        continue
                    if not line.startswith("data:") or not line[5:].strip():
                        continue
                    try:
                        data = json.loads(line[5:].strip())
                    except json.JSONDecodeError:
                        log.warning("anthropic stream: unparseable data line skipped")
                        continue

                    if event_type == "message_start":
                        usage = data.get("message", {}).get("usage", {})
                        input_tokens = sum(int(usage.get(k) or 0) for k in (
                            "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
                    elif event_type == "content_block_start":
                        block = data.get("content_block", {})
                        blocks[data.get("index", 0)] = {
                            "type": block.get("type"), "id": block.get("id", ""),
                            "name": block.get("name", ""), "text": "", "json": "", "signature": ""}
                    elif event_type == "content_block_delta":
                        b = blocks.get(data.get("index", 0))
                        delta = data.get("delta", {})
                        kind = delta.get("type")
                        if kind == "text_delta":
                            if b is not None:
                                b["text"] += delta.get("text", "")
                            yield TextDelta(delta.get("text", ""))
                        elif kind == "thinking_delta":
                            if b is not None:
                                b["text"] += delta.get("thinking", "")
                            if delta.get("thinking"):
                                yield ThinkingDelta(delta["thinking"])
                        elif kind == "signature_delta" and b is not None:
                            b["signature"] += delta.get("signature", "")
                        elif kind == "input_json_delta" and b is not None:
                            b["json"] += delta.get("partial_json", "")
                    elif event_type == "message_delta":
                        output_tokens = int(data.get("usage", {}).get("output_tokens") or output_tokens)
                        stop = data.get("delta", {}).get("stop_reason") or stop
                    elif event_type == "error":
                        msg = data.get("error", {}).get("message", "unknown upstream error")
                        log.error("anthropic stream error err=%s", msg)
                        yield ProviderError(f"Anthropic: {msg}")
                        return

        if stop is None:
            yield ProviderError("Anthropic: the stream ended before the reply finished")
            return
        if stop == "refusal":
            yield ProviderError("Claude declined to answer this (refusal).")
            return
        yield Usage(input_tokens, output_tokens, estimated=False)
        calls, content = [], []
        for _, b in sorted(blocks.items()):
            if b["type"] == "thinking":
                content.append({"type": "thinking", "thinking": b["text"], "signature": b["signature"]})
            elif b["type"] == "text" and b["text"]:
                content.append({"type": "text", "text": b["text"]})
            elif b["type"] == "tool_use":
                args = _parse_json(b["json"]) or {}
                calls.append(ToolCall(b["id"], b["name"], args))
                content.append({"type": "tool_use", "id": b["id"], "name": b["name"], "input": args})
        yield TurnEnd(stop="tool_use" if stop == "tool_use" else
                      "max_tokens" if stop == "max_tokens" else "end",
                      tool_calls=tuple(calls), assistant={"role": "assistant", "content": content})


# ── OpenAI-shaped chat (Ollama, OpenRouter) ───────────────────────────────────

def to_openai_wire(system: str, messages: list[dict]) -> list[dict]:
    """Canonical messages to the OpenAI chat shape, at the HTTP boundary only:
    system first, assistant tool_use blocks as tool_calls, tool_result
    blocks as role=tool messages."""
    wire: list[dict] = [{"role": "system", "content": system}] if system else []
    for m in messages:
        role, content = m.get("role"), m.get("content")
        if not isinstance(content, list):
            wire.append({"role": role, "content": content})
            continue
        texts = "\n".join(b.get("text", "") for b in content if b.get("type") == "text")
        if role == "assistant":
            calls = [{"id": b["id"], "type": "function",
                      "function": {"name": b["name"], "arguments": json.dumps(b.get("input", {}))}}
                     for b in content if b.get("type") == "tool_use"]
            msg: dict = {"role": "assistant", "content": texts or None}
            if calls:
                msg["tool_calls"] = calls
            wire.append(msg)
            continue
        if texts:
            wire.append({"role": "user", "content": texts})
        for b in content:
            if b.get("type") == "tool_result":
                text = str(b.get("content", ""))
                wire.append({"role": "tool", "tool_call_id": b["tool_use_id"],
                             "content": f"Error: {text}" if b.get("is_error") else text})
    return wire


# How Ollama and OpenRouter refuse a request, before any output, because the model can't use tools.
_NO_TOOLS = re.compile(r"does not support tools|support tool use", re.I)


class OpenAIChatProvider:
    """Ollama by default; OpenRouterProvider points it elsewhere."""
    name = "local"
    label = "Ollama"

    def __init__(self, *, url: str, headers: dict | None = None,
                 client_factory: ClientFactory = default_client, max_retries: int = 2,
                 progress_interval: float = config.PROGRESS_HEARTBEAT_SECONDS):
        self.url = url
        self.headers = headers or {}
        self.client_factory = client_factory
        self.max_retries = max_retries
        self.progress_interval = progress_interval   # tests set 0 to force Status events
        self.guardrail_rescues = 0
        self.guardrail_retries = 0

    async def _attempt(self, model: str, wire: list[dict], tools: list[dict], live: bool,
                       state: dict) -> AsyncIterator[Event]:
        """One HTTP round-trip. Text streams out only when live; a retry
        attempt is buffered until accepted. Fills state[text|calls|finish]."""
        text = ""
        calls: dict[int, dict] = {}
        finish = None
        last_progress = time.monotonic()
        body: dict = {"model": model, "messages": wire, "stream": True,
                      "stream_options": {"include_usage": True}}
        if tools:
            body["tools"] = tools
        async with self.client_factory() as client:
            async with client.stream("POST", self.url, json=body, headers=self.headers) as r:
                if r.status_code != 200:
                    err = _error_text(await r.aread(), r.status_code)
                    log.error("%s request failed model=%s status=%d err=%s",
                              self.name, model, r.status_code, err)
                    yield ProviderError(f"{self.label}: {err}")
                    return
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    try:
                        data = json.loads(raw)
                    except json.JSONDecodeError:
                        log.warning("%s stream: unparseable data line skipped", self.name)
                        continue
                    usage = data.get("usage")
                    if isinstance(usage, dict):
                        state["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                        state["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                    if data.get("error"):
                        err = data["error"]
                        msg = err.get("message") if isinstance(err, dict) else str(err)
                        log.error("%s stream error model=%s err=%s", self.name, model, msg)
                        yield ProviderError(f"{self.label}: {msg}")
                        return
                    choice = (data.get("choices") or [{}])[0]
                    delta = choice.get("delta") or {}
                    finish = choice.get("finish_reason") or finish
                    thinking = delta.get("reasoning") or delta.get("reasoning_content") or ""
                    if thinking and live:
                        yield ThinkingDelta(thinking)
                    if delta.get("content"):
                        text += delta["content"]
                        state["chars"] += len(delta["content"])
                        if live:
                            yield TextDelta(delta["content"])
                    for tc in delta.get("tool_calls") or []:
                        entry = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                        fn = tc.get("function") or {}
                        entry["id"] = tc.get("id") or entry["id"]
                        entry["name"] = fn.get("name") or entry["name"]
                        entry["args"] += fn.get("arguments") or ""
                    hidden = bool(calls) or (bool(text) and not live)
                    if hidden and time.monotonic() - last_progress >= self.progress_interval:
                        last_progress = time.monotonic()
                        if calls:
                            names = ", ".join(e["name"] or "tool" for _, e in sorted(calls.items()))
                            chars = sum(len(e["args"]) for e in calls.values())
                            yield Status(f"{model} writing {names} call… {chars:,} chars")
                        else:
                            yield Status(f"{model} retrying… {len(text):,} chars")
        state.update(text=text, calls=calls, finish=finish)

    def _classify(self, text: str, calls: dict, finish: str | None,
                  names: list[str]) -> tuple[str, dict]:
        """('text', {}) | ('tools', resolved calls) | ('retry', {'reason': …})."""
        if not names:
            return "text", {}
        if finish == "tool_calls" and calls:
            resolved = {}
            for idx, tc in calls.items():
                if _parse_json(tc["args"]) is not None:
                    resolved[idx] = tc
                    continue
                rescued = rescue_tool_call(tc["args"], [tc["name"]] if tc["name"] else names)
                if not rescued:
                    return "retry", {"reason": f"malformed tool-call JSON for '{tc['name'] or '?'}'"}
                resolved[idx] = {**tc, "args": json.dumps(rescued[0].args)}
                self.guardrail_rescues += 1
            return "tools", resolved
        if finish == "tool_calls":
            return "retry", {"reason": "empty tool_calls with no fragments"}
        rescued = rescue_tool_call(text, names) if text.strip() else []
        if rescued:
            self.guardrail_rescues += 1
            return "tools", {i: {"id": f"rescued-{i}", "name": r.tool, "args": json.dumps(r.args)}
                             for i, r in enumerate(rescued)}
        return "text", {}

    async def stream(self, messages: list[dict], *, model: str, system: str,
                     tools: list[ToolSpec], max_tokens: int) -> AsyncIterator[Event]:
        wire = to_openai_wire(system, messages)
        wire_tools = [{"type": "function", "function": {
            "name": t.name, "description": t.description, "parameters": t.input_schema}}
            for t in tools]
        names = [t.name for t in tools]
        tracker = ErrorTracker(max_retries=self.max_retries)
        state: dict = {"prompt_tokens": 0, "completion_tokens": 0, "chars": 0}
        attempt, live = wire, True
        while True:
            refused = False
            async for ev in self._attempt(model, attempt, wire_tools, live, state):
                if isinstance(ev, ProviderError) and wire_tools and _NO_TOOLS.search(ev.message):
                    refused = True
                    break
                yield ev
                if isinstance(ev, ProviderError):
                    return
            if refused:
                log.warning("%s model=%s takes no tools; answering without them", self.name, model)
                wire_tools, names = [], []
                continue
            text, calls, finish = state["text"], state["calls"], state["finish"]
            outcome, resolved = self._classify(text, calls, finish, names)
            if outcome == "retry":
                tracker.record_retry()
                self.guardrail_retries += 1
                log.warning("%s guardrail nudge model=%s reason=%s", self.name, model, resolved["reason"])
                if not tracker.retries_exhausted:
                    yield Status(f"{model} produced a garbled tool call, retrying…")
                    attempt = attempt + [
                        {"role": "assistant", "content": text or None, "tool_calls": [
                            {"id": c["id"], "type": "function",
                             "function": {"name": c["name"], "arguments": c["args"]}}
                            for _, c in sorted(calls.items())]},
                        {"role": "user", "content": retry_nudge(text)},
                    ]
                    live = False
                    continue
                # Exhausted: answer with what the last attempt said, without tools.
                log.warning("%s guardrail exhausted model=%s", self.name, model)
                outcome, resolved = "text", {}
            if not live and text:
                yield TextDelta(text)
            break

        if state["prompt_tokens"] or state["completion_tokens"]:
            yield Usage(state["prompt_tokens"], state["completion_tokens"], estimated=False)
        else:
            yield Usage(estimate_tokens(json.dumps(wire)), estimate_tokens("x" * state["chars"]),
                        estimated=True)
        tool_calls = tuple(ToolCall(c["id"], c["name"], _parse_json(c["args"]) or {})
                           for _, c in sorted(resolved.items()))
        content: list[dict] = [{"type": "text", "text": text}] if text else []
        content += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input}
                    for c in tool_calls]
        yield TurnEnd(stop="tool_use" if tool_calls else
                      "max_tokens" if finish == "length" else "end",
                      tool_calls=tool_calls, assistant={"role": "assistant", "content": content})


class OpenRouterProvider(OpenAIChatProvider):
    """Same wire, on OpenRouter with bearer auth and attribution headers. One
    nudge at most for a garbled tool call: retries cost money."""
    name = "openrouter"
    label = "OpenRouter"

    def __init__(self, *, headers: dict, client_factory: ClientFactory = default_client):
        super().__init__(url=config.OPENROUTER_URL, headers=headers,
                         client_factory=client_factory, max_retries=1)


def ollama_provider(client_factory: ClientFactory = default_client) -> OpenAIChatProvider:
    return OpenAIChatProvider(url=f"{config.OLLAMA_HOST}/v1/chat/completions",
                              client_factory=client_factory)
