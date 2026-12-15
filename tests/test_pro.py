"""Pro mode's `claude -p` runner, against a fake subprocess: stream-json
parsing, quota detection, the stateless one-shot command, and cleanup."""
import asyncio
import json

import pytest

import apptools
from streaming import pro
from streaming.events import ProviderError, TextDelta, TurnEnd, Usage
from tests.fakes import collect


class FakeStdin:
    def __init__(self):
        self.data = b""
        self.closed = False

    def write(self, b):
        self.data += b

    async def drain(self):
        return None

    def close(self):
        self.closed = True


class FakeStderr:
    def __init__(self, data=b""):
        self.data = data

    async def read(self):
        return self.data


class FakeProc:
    def __init__(self, lines, returncode=0, stderr=b"", hang=False, ignore_term=False):
        self._lines = [json.dumps(x).encode() + b"\n" for x in lines]
        self._final = returncode
        self._hang = hang
        self._ignore_term = ignore_term
        self._exited = asyncio.Event()
        self.returncode = None
        self.pid = 4242
        self.stdin = FakeStdin()
        self.stderr = FakeStderr(stderr)
        self.signals: list[str] = []
        self.stdout = self._stdout()

    async def _stdout(self):
        for line in self._lines:
            yield line
        if self._hang:
            await self._exited.wait()
        else:
            self._exit(self._final)

    def _exit(self, code):
        self.returncode = code
        self._exited.set()

    async def wait(self):
        await self._exited.wait()
        return self.returncode

    def terminate(self):
        self.signals.append("TERM")
        if not self._ignore_term:
            self._exit(-15)

    def kill(self):
        self.signals.append("KILL")
        self._exit(-9)


def spawner(proc, seen):
    async def spawn(*cmd, **kw):
        seen["cmd"], seen["env"] = list(cmd), kw["env"]
        seen["open_tokens"] = dict(apptools._runs)
        return proc
    return spawn


# The CLI's first event; a run without our plugin would have no WebFetch guard.
INIT = {"type": "system", "subtype": "init", "plugins": [{"name": "bix-ai"}]}


def stream(provider, messages=None):
    return provider.stream(messages or [{"role": "user", "content": "hi"}], model="claude-sonnet-5-5",
                           system="SYS", tools=[], max_tokens=100)


def delta(text):
    return {"type": "stream_event", "event": {"type": "content_block_delta", "index": 0,
                                              "delta": {"type": "text_delta", "text": text}}}


def test_partial_deltas_stream_once_and_the_context_goes_in_on_stdin(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    proc = FakeProc([
        INIT,
        delta("Hel"), delta("lo"),
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Hello"}],
                                          "usage": {"input_tokens": 3, "output_tokens": 2}}},
        {"type": "result", "is_error": False, "usage": {"input_tokens": 10, "output_tokens": 2,
                                                        "cache_read_input_tokens": 5}},
    ])
    seen: dict = {}
    run = apptools.RunContext(1, None, 9)
    provider = pro.ProProvider(run, spawn=spawner(proc, seen))
    messages = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "SECOND " + "x" * 200_000}]
    events = asyncio.run(collect(stream(provider, messages)))

    assert [e.text for e in events if isinstance(e, TextDelta)] == ["Hel", "lo"]
    assert events[-2:] == [Usage(15, 2, estimated=False),
                           TurnEnd(stop="end", assistant={"role": "assistant", "content": "Hello"})]
    prompt = proc.stdin.data.decode()
    assert proc.stdin.closed and "User: first" in prompt and "Assistant: answer" in prompt
    assert prompt.endswith("SECOND " + "x" * 200_000)          # nothing truncated
    assert not any("SECOND" in arg for arg in seen["cmd"])      # never on argv (128 KB cap)
    assert "--no-session-persistence" in seen["cmd"] and "--resume" not in seen["cmd"]
    assert "ANTHROPIC_API_KEY" not in seen["env"]
    # The MCP config carries a token that is open for the run and closed after it.
    token = json.loads(seen["cmd"][seen["cmd"].index("--mcp-config") + 1])["mcpServers"]["bix"]["env"]["BIX_RUN_TOKEN"]
    assert seen["open_tokens"][token] == apptools.RunContext(1, None, 9, "claude-sonnet-5-5", 4)
    assert token not in apptools._runs


@pytest.mark.parametrize("lines,returncode,stderr,quota", [
    ([{"type": "result", "is_error": True, "result": "Claude usage limit reached"}], 0, b"", True),
    ([{"type": "result", "is_error": True, "errors": ["something broke"]}], 0, b"", False),
    ([], 1, b"Error: 529 overloaded", True),
    ([], 1, b"boom", False),
    ([], 0, b"", False),   # exit 0 with no output is still a failure
])
def test_failures_end_in_one_error_and_quota_is_flagged(lines, returncode, stderr, quota):
    proc = FakeProc(lines, returncode=returncode, stderr=stderr)
    events = asyncio.run(collect(stream(pro.ProProvider(None, spawn=spawner(proc, {})))))
    assert len(events) == 1 and isinstance(events[0], ProviderError)
    assert events[0].quota is quota


@pytest.mark.parametrize("ignore_term,signals", [(False, ["TERM"]), (True, ["TERM", "KILL"])])
def test_a_stream_closed_early_reaps_the_cli(monkeypatch, ignore_term, signals):
    monkeypatch.setattr(pro, "REAP_TIMEOUT_S", 0.05)
    proc = FakeProc([delta("partial")], hang=True, ignore_term=ignore_term)

    async def consume_one_then_close():
        gen = stream(pro.ProProvider(None, spawn=spawner(proc, {})))
        first = await gen.__anext__()
        await gen.aclose()            # what a client disconnect does
        return first

    assert asyncio.run(consume_one_then_close()) == TextDelta("partial")
    assert proc.signals == signals and proc.returncode is not None
