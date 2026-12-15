"""The settings panel's routes: the saved agent cap, and live readings that
never pass a failure off as a value."""
import httpx
import pytest
from fastapi.testclient import TestClient

import access
import config
import models
import system
from tests.test_pro import FakeProc, delta, spawner


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(access, "allowed", lambda _request: True)
    import main
    with TestClient(main.app) as c:
        yield c


def test_only_an_integer_from_1_to_10_is_saved(api):
    assert api.get("/api/settings").json() == {"max_agents": 4}
    for good in (1, 10):
        assert api.put("/api/settings", json={"max_agents": good}).json() == {"max_agents": good}
    for bad in (0, 11, -1, 4.0, 4.5, "4", True, None):
        assert api.put("/api/settings", json={"max_agents": bad}).status_code == 400, bad
    assert api.put("/api/settings", json={}).status_code == 400
    assert api.get("/api/settings").json() == {"max_agents": 10}


def test_saving_needs_an_access_login(monkeypatch):
    monkeypatch.setattr(config, "ACCESS_AUD", "")
    import main
    with TestClient(main.app) as c:
        assert c.put("/api/settings", json={"max_agents": 9}).status_code == 403
        assert c.get("/api/settings").json() == {"max_agents": 4}


def test_the_saved_cap_reaches_the_next_pro_reply(api, monkeypatch):
    seen: dict = {}

    async def spawn(*cmd, **kw):
        return await spawner(FakeProc([delta("hi"), {"type": "result", "is_error": False}]), seen)(*cmd, **kw)
    monkeypatch.setattr(models, "pro_spawn", spawn)
    conv = api.post("/api/conversations", json={"mode": "pro", "model": "claude-sonnet-5-5"}).json()

    def cap_of_next_reply():
        assert api.post(f"/api/conversations/{conv['id']}/messages", json={"content": "q"}).status_code == 200
        return seen["env"]["CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS"]

    assert cap_of_next_reply() == "4"
    api.put("/api/settings", json={"max_agents": 7})
    assert cap_of_next_reply() == "7"


def refuse(request):
    raise httpx.ConnectError("refused", request=request)


@pytest.mark.parametrize("answer,expected", [
    (lambda _r: httpx.Response(200, json={"models": [{"name": "m:1", "size": 22, "size_vram": 7}]}),
     {"ok": True, "models": [{"name": "m:1", "vram_bytes": 7}]}),
    (lambda _r: httpx.Response(200, json={"models": []}), {"ok": True, "models": []}),
    (refuse, None),
    (lambda _r: httpx.Response(500, json={"error": "boom"}), None),
    (lambda _r: httpx.Response(200, json={"models": [{"name": "m:1"}]}), None),   # no size_vram: unknown, not 0
])
def test_no_model_loaded_is_not_the_same_as_ollama_unreachable(api, monkeypatch, answer, expected):
    monkeypatch.setattr(models, "client_factory",
                        lambda: httpx.AsyncClient(transport=httpx.MockTransport(answer)))
    gpu = api.get("/api/system").json()["gpu"]
    if expected is None:
        assert gpu["ok"] is False and gpu["message"] and "models" not in gpu
    else:
        assert gpu == expected


def test_unreadable_cpu_and_ram_are_null_not_zero(api, monkeypatch, tmp_path):
    monkeypatch.setattr(models, "client_factory",
                        lambda: httpx.AsyncClient(transport=httpx.MockTransport(refuse)))
    monkeypatch.setattr(system, "PROC", tmp_path)
    r = api.get("/api/system").json()
    assert r["cpu_percent"] is None and r["ram"] is None
