"""Matt's shared bix tools (sharedtools.py), run by a host service over a Unix socket: offered
to local and Pro turns, every call forwarded, failures shown as tool errors, and nothing else
broken while the service is down. The service here is a fake speaking the wire protocol."""
import json
import logging
import re
import shutil
import socketserver
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

import config
import model_admin
import models
from tests.fakes import FakeClient, ollama_text, openai_lines
from tests.test_capabilities import ALL as PRO_ONLY, call, client, listed

TODOS = {"id": "jobs.list_todos", "name": "list_todos", "kind": "read", "description": "Matt's todos",
         "input_schema": {"type": "object", "properties": {"project": {"type": "string"}}}}


def ok(text):
    return {"v": 1, "result": "ok", "text": text}


class FakeToold:
    """The host service: answers list with `tools`, and call with `on_call(request)`
    (a reply object, or raw bytes sent as they are). Records every request."""

    def __init__(self, path: Path, tools: list[dict], on_call: Callable[[dict], dict | bytes]):
        self.path, self.tools, self.on_call = path, tools, on_call
        self.requests: list[dict] = []
        self._server: socketserver.ThreadingUnixStreamServer | None = None

    def start(self):
        fake = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                request = json.loads(self.rfile.readline())
                fake.requests.append(request)
                reply = {"v": 1, "tools": fake.tools} if request["op"] == "list" else fake.on_call(request)
                self.wfile.write(reply if isinstance(reply, bytes) else json.dumps(reply).encode() + b"\n")

        self._server = socketserver.ThreadingUnixStreamServer(str(self.path), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def stop(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self.path.unlink()
            self._server = None

    def calls(self):
        return [r for r in self.requests if r["op"] == "call"]


@pytest.fixture
def sock(monkeypatch):
    """A socket path short enough for AF_UNIX, set as BIX_TOOLD_SOCKET."""
    d = Path(tempfile.mkdtemp(prefix="toold-"))
    path = d / "s.sock"
    monkeypatch.setattr(config, "BIX_TOOLD_SOCKET", str(path))
    yield path
    shutil.rmtree(d)


@pytest.fixture
def toold(sock):
    fake = FakeToold(sock, [TODOS], lambda r: ok(f"todos for {r['args'].get('project', 'all')}"))
    fake.start()
    yield fake
    fake.stop()


@pytest.fixture
def local(monkeypatch):
    async def allowed(_model):
        return True
    monkeypatch.setattr(model_admin, "is_allowed_local_model", allowed)

    def ask(c, upstream):
        monkeypatch.setattr(models, "client_factory", lambda: upstream)
        conv = c.post("/api/conversations", json={}).json()
        r = c.post(f"/api/conversations/{conv['id']}/messages",
                   json={"content": "what's on my list?", "mode": "local", "model": "m"})
        assert r.status_code == 200, r.text
        return r.text
    return ask


def tool_call(name, args):
    return openai_lines([
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {
            "name": name, "arguments": json.dumps(args)}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}])


def offered_to_local(request: dict) -> list[str]:
    return [t["function"]["name"] for t in request.get("tools", [])]


def usage_lines(caplog):
    return [m.getMessage() for m in caplog.records
            if m.name == "router" and re.fullmatch(r"tool call agent=\S+ tool=\S+ result=\w+ ms=\d+",
                                                   m.getMessage())]


def problems(caplog):
    return [m.getMessage() for m in caplog.records if m.levelno >= logging.ERROR]


def test_a_local_turn_is_offered_the_shared_tools_and_one_runs_on_the_service(monkeypatch, toold, local,
                                                                              caplog):
    upstream = FakeClient([tool_call("list_todos", {"project": "jobs"}), ollama_text("done")])
    with caplog.at_level(logging.INFO, logger="router"), client(monkeypatch) as (c, _):
        body = local(c, upstream)
    assert offered_to_local(upstream.requests[0]) == ["list_todos"]
    assert toold.calls() == [{"v": 1, "op": "call", "name": "list_todos", "args": {"project": "jobs"}}]
    [result] = [m for m in upstream.requests[1]["messages"] if m["role"] == "tool"]
    assert result["content"] == "todos for jobs"
    assert "done" in body
    assert usage_lines(caplog) == []   # the service logs it; ai.Bix logging it too would count it twice


def test_a_pro_run_lists_and_calls_through_the_service_and_gates_only_its_own(monkeypatch, toold, caplog):
    clash = {**TODOS, "id": "jobs.clash", "name": "capabilities"}
    toold.tools = [TODOS, clash]
    with caplog.at_level(logging.INFO, logger="router"), client(monkeypatch) as (c, headers):
        assert listed(c, headers) == [*PRO_ONLY, "list_todos"]
        assert call(c, headers, "list_todos") == {"is_error": False, "text": "todos for all"}
        mine = call(c, headers, "capabilities")
        unknown = call(c, headers, "not_listed")
    assert mine["is_error"] is False and "list_todos: Matt's todos" in mine["text"]
    assert unknown == {"is_error": True, "text": "Unknown tool: not_listed"}
    assert [r["name"] for r in toold.calls()] == ["list_todos"]
    assert problems(caplog) == [
        "shared bix tool ERROR: entry 1: jobs.clash is named capabilities, which ai.Bix already has; skipped"]
    [line] = usage_lines(caplog)
    assert line.startswith("tool call agent=ai-bix tool=ai-router.capabilities result=ok ")


@pytest.mark.parametrize("reply, text", [
    ({"v": 1, "result": "refused", "text": "Not run: list_todos is switched off"},
     "Not run: list_todos is switched off"),
    (b"not json\n", "The bix tool service is unavailable (reply isn't JSON); list_todos gave no result."),
    ({"v": 1, "result": "ok"}, "The bix tool service is unavailable (call reply has no valid result and "
                               "text); list_todos gave no result."),
    (json.dumps(ok("x" * 300_000)).encode() + b"\n",
     "The bix tool service is unavailable (reply over 256 KiB); list_todos gave no result."),
], ids=["refused", "not-json", "no-text", "oversized"])
def test_a_call_that_isnt_ok_is_a_tool_error_with_the_reason(monkeypatch, toold, reply, text):
    toold.on_call = lambda _r: reply
    with client(monkeypatch) as (c, headers):
        assert "list_todos" in listed(c, headers)
        assert call(c, headers, "list_todos") == {"is_error": True, "text": text}


def test_while_the_service_is_down_only_the_shared_tools_are_missing(monkeypatch, sock, local, caplog):
    upstream = FakeClient([ollama_text("still here")])
    toold = FakeToold(sock, [TODOS], lambda _r: ok("todos"))
    with caplog.at_level(logging.INFO, logger="router"), client(monkeypatch) as (c, headers):
        assert "still here" in local(c, upstream)
        assert listed(c, headers) == PRO_ONLY
        assert call(c, headers, "capabilities")["is_error"] is False
        assert call(c, headers, "list_todos") == {"is_error": True, "text": "Unknown tool: list_todos"}
        assert len(problems(caplog)) == 1   # once for the outage, not once per turn
        toold.start()
        assert listed(c, headers) == [*PRO_ONLY, "list_todos"]
        toold.stop()   # gone between the listing and the call
        r = call(c, headers, "list_todos")
    assert offered_to_local(upstream.requests[0]) == []
    assert r["is_error"] is True and r["text"].startswith("The bix tool service is unavailable (can't reach")
    logged = [(m.levelname, m.getMessage().split(":")[0]) for m in caplog.records
              if m.levelno >= logging.ERROR or "reachable again" in m.getMessage()]
    assert logged == [("ERROR", "shared bix tools FAILED"), ("INFO", "shared bix tools reachable again"),
                      ("ERROR", "shared bix tools FAILED")]
