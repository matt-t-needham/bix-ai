"""The switches on mcp.bix.computer (capgate.py) through the real routes and the
real gate module: allowed = ceiling - toggles, checked on every call, fail closed."""
import logging
import re
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

import access
import apptools
import config
import model_admin
import models
from tests.conftest import write_toggles
from tests.fakes import FakeClient, ollama_text

ALL = ["capabilities", "list_threads", "read_thread"]


@contextmanager
def client(monkeypatch):
    """The app, started (so the gate loads), with an open Pro run's headers."""
    monkeypatch.setattr(access, "allowed", lambda _request: True)
    import main
    with TestClient(main.app, client=("127.0.0.1", 50000)) as c:
        token = apptools.open_run(apptools.RunContext(1, None, 2, "claude-sonnet-5-5", 3))
        try:
            yield c, {"x-bix-run-token": token}
        finally:
            apptools.close_run(token)


@pytest.fixture
def api(monkeypatch):
    with client(monkeypatch) as c:
        yield c


def listed(c, headers):
    r = c.get("/internal/mcp/tools", headers=headers)
    assert r.status_code == 200, r.text
    return [t["name"] for t in r.json()["tools"]]


def call(c, headers, name):
    return c.post("/internal/mcp/tool", headers=headers, json={"name": name, "arguments": {}}).json()


def test_a_switched_off_tool_is_hidden_and_refused_until_switched_back_on(api, capabilities, caplog):
    c, headers = api
    assert listed(c, headers) == ALL
    write_toggles(capabilities, ["ai-router.capabilities"])
    assert listed(c, headers) == ["list_threads", "read_thread"]
    caplog.clear()   # the listings' lines (no shared tool service here)
    with caplog.at_level(logging.WARNING, logger="router"):
        r = call(c, headers, "capabilities")
    assert r == {"is_error": True, "text": "Not run: capabilities is switched off on mcp.bix.computer "
                                           "(ai-router.capabilities is switched off for ai-bix)."}
    logged = [m.getMessage() for m in caplog.records if m.name == "router"]
    assert logged[0] == "tool call REFUSED by mcp.bix switches tool=ai-router.capabilities"
    assert len(logged) == 2 and re.fullmatch(
        r"tool call agent=ai-bix tool=ai-router\.capabilities result=refused ms=\d+", logged[1])
    write_toggles(capabilities, [], all_off=True)
    assert listed(c, headers) == []
    write_toggles(capabilities, [])
    assert listed(c, headers) == ALL
    r = call(c, headers, "capabilities")
    assert r["is_error"] is False and "Sonnet 5.5" in r["text"]


@pytest.mark.parametrize("broken", ["unset", "unloadable"])
def test_without_the_gate_module_every_tool_is_refused_and_chat_still_works(monkeypatch, tmp_path, broken,
                                                                            caplog):
    if broken == "unset":
        monkeypatch.setattr(config, "CAPABILITIES_MODULE_DIR", "")
    else:
        (tmp_path / "capabilities.py").write_text("raise RuntimeError('half-written mount')\n")
        monkeypatch.setattr(config, "CAPABILITIES_MODULE_DIR", str(tmp_path))
    upstream = FakeClient([ollama_text("still here")])
    monkeypatch.setattr(models, "client_factory", lambda: upstream)

    async def allowed(_model):
        return True
    monkeypatch.setattr(model_admin, "is_allowed_local_model", allowed)
    with caplog.at_level(logging.ERROR, logger="router"):
        with client(monkeypatch) as (c, headers):
            assert any("capabilities gate FAILED" in r.getMessage() for r in caplog.records
                       if r.levelno == logging.ERROR)
            assert listed(c, headers) == []
            for name in ALL:
                r = call(c, headers, name)
                assert r["is_error"] is True and r["text"].startswith(
                    f"Not run: {name} is switched off on mcp.bix.computer (ai.Bix couldn't load"), r
            conv = c.post("/api/conversations", json={}).json()
            r = c.post(f"/api/conversations/{conv['id']}/messages",
                       json={"content": "hi", "mode": "local", "model": "m"})
            assert r.status_code == 200 and "still here" in r.text


def test_without_the_switches_file_read_tools_stay_on(api, capabilities):
    c, headers = api
    capabilities.unlink()
    assert listed(c, headers) == ALL
    assert call(c, headers, "list_threads")["is_error"] is False
