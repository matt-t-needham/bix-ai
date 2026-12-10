"""Fakes and helpers shared across the suite."""
import json


# ── Fake httpx client ─────────────────────────────────────────────────────────

class FakeResp:
    def __init__(self, lines, status_code=200, body=b"{}"):
        self.status_code = status_code
        self._lines = lines
        self._body = body

    async def aiter_lines(self):
        for line in self._lines:
            yield line

    async def aread(self):
        return self._body


class _StreamCtx:
    def __init__(self, resp):
        self._resp = resp

    async def __aenter__(self):
        return self._resp

    async def __aexit__(self, *exc):
        return False


class FakeClient:
    """One queued response per HTTP round-trip; records request bodies."""

    def __init__(self, turns, status_code=200, body=b"{}", raise_on_stream=None):
        self.turns = list(turns)
        self.status_code = status_code
        self.body = body
        self.raise_on_stream = raise_on_stream
        self.requests: list[dict] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def stream(self, method, url, **kwargs):
        if self.raise_on_stream is not None:
            raise self.raise_on_stream
        # A snapshot, as httpx serialises at send time: callers keep mutating lists.
        self.requests.append(json.loads(json.dumps(kwargs.get("json", {}))))
        lines = self.turns[len(self.requests) - 1]
        return _StreamCtx(FakeResp(lines, self.status_code, self.body))


def claude_lines(events):
    """Anthropic-style `event:`/`data:` lines."""
    out = []
    for ev, data in events:
        out += [f"event: {ev}", f"data: {json.dumps(data)}", ""]
    return out


def openai_lines(chunks):
    """OpenAI-style `data:` lines plus the [DONE] sentinel."""
    return [f"data: {json.dumps(c)}" for c in chunks] + ["data: [DONE]"]


def ollama_text(text):
    return openai_lines([{"choices": [{"delta": {"content": text}}]},
                         {"choices": [{"delta": {}, "finish_reason": "stop"}]}])


async def collect(agen):
    return [x async for x in agen]


def parse_sse(body: str) -> list[tuple[str, dict]]:
    """[(event, data)] from a whole SSE response body, keepalives dropped."""
    out = []
    for block in body.split("\n\n"):
        event, data = None, None
        for line in block.split("\n"):
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:].strip())
        if event:
            out.append((event, data))
    return out
