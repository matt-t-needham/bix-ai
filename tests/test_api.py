"""The HTTP/SSE API (docs/api.md) driven end to end through FastAPI, with
the model network faked."""
import pytest
from fastapi.testclient import TestClient

import access
import config
import db
import model_admin
import models
import openrouter
from tests.fakes import FakeClient, ollama_text, parse_sse


@pytest.fixture
def upstream(monkeypatch):
    """The fake model endpoint every provider talks to; queue responses on .turns."""
    client = FakeClient([])
    monkeypatch.setattr(models, "client_factory", lambda: client)

    async def allowed(_model):
        return True
    monkeypatch.setattr(model_admin, "is_allowed_local_model", allowed)
    return client


@pytest.fixture
def api(monkeypatch, upstream):
    monkeypatch.setattr(access, "allowed", lambda _request: True)
    import main
    with TestClient(main.app, client=("127.0.0.1", 50000)) as c:
        yield c


def send(api, path, content, **choice):
    r = api.post(path, json={"content": content, **choice})
    assert r.status_code == 200, r.text
    return parse_sse(r.text)


def offsets(text, quote):
    start = text.index(quote)
    return {"start": start, "end": start + len(quote), "quote": quote}


def test_main_thread_side_thread_and_fold_back(api, upstream):
    conv = api.post("/api/conversations", json={}).json()
    assert (conv["mode"], conv["model"]) == (config.DEFAULT_MODE, config.DEFAULT_MODEL)

    upstream.turns.append(ollama_text("Plant tomatoes and basil."))
    events = send(api, f"/api/conversations/{conv['id']}/messages", "What should I plant?")
    assert [e for e, _ in events] == ["user_message", "assistant_message", "text", "usage", "done"]
    reply_id = events[-1][1]["assistant_message_id"]
    assert events[-1][1]["status"] == "complete"

    anchor = api.post(f"/api/conversations/{conv['id']}/anchors", json={
        "message_id": reply_id, "kind": "thread", **offsets("Plant tomatoes and basil.", "tomatoes")})
    assert anchor.status_code == 201
    thread_id = anchor.json()["thread"]["id"]

    upstream.turns.append(ollama_text("Cherry tomatoes suit pots."))
    send(api, f"/api/threads/{thread_id}/messages", "Which tomatoes?")
    upstream.turns.append(ollama_text("Cherry tomatoes, in pots."))
    done = api.post(f"/api/threads/{thread_id}/done")
    assert done.status_code == 200
    assert done.json()["summary"] == "Cherry tomatoes, in pots."
    assert done.json()["folded_after_message_id"] == reply_id

    upstream.turns.append(ollama_text("Basil next."))
    send(api, f"/api/conversations/{conv['id']}/messages", "And herbs?")
    sent = upstream.requests[-1]["messages"]
    assert "Which tomatoes?" in sent[-1]["content"] and sent[-1]["content"].endswith("And herbs?")

    full = api.get(f"/api/conversations/{conv['id']}").json()
    assert full["conversation"]["title"] == "What should I plant?"
    assert [t["status"] for t in full["threads"]] == ["done"]
    assert [m["content"] for m in full["messages"] if m["thread_id"] is None] == [
        "What should I plant?", "Plant tomatoes and basil.", "And herbs?", "Basil next."]
    spend = db.run_sync(lambda c: c.execute("SELECT COUNT(*) FROM spend").fetchone()[0])
    assert spend == 4   # three replies and one summary


def test_title_is_plain_text_cut_on_a_word_boundary(api, upstream):
    conv = api.post("/api/conversations", json={}).json()
    upstream.turns.append(ollama_text("ok"))
    # Plain text is 81 chars and the 79-char cut lands inside "planters".
    send(api, f"/api/conversations/{conv['id']}/messages",
         "\n## Put each herb name in **bold**, link [Basil](https://example.com/basil) and quote "
         "`sage` for the windowsill planters\nSecond line")
    title = api.get(f"/api/conversations/{conv['id']}").json()["conversation"]["title"]
    assert title == "Put each herb name in bold, link Basil and quote sage for the windowsill…"


def test_a_failed_summary_leaves_the_thread_open(api, upstream):
    conv = api.post("/api/conversations", json={}).json()
    upstream.turns.append(ollama_text("Answer ALPHA."))
    reply_id = send(api, f"/api/conversations/{conv['id']}/messages", "q")[-1][1]["assistant_message_id"]
    thread_id = api.post(f"/api/conversations/{conv['id']}/anchors", json={
        "message_id": reply_id, "kind": "thread", **offsets("Answer ALPHA.", "ALPHA")}).json()["thread"]["id"]
    assert api.post(f"/api/threads/{thread_id}/done").status_code == 400   # no reply yet

    upstream.turns.append(ollama_text("thread reply"))
    send(api, f"/api/threads/{thread_id}/messages", "tq")
    upstream.turns.append(["data: {\"error\": \"model unloaded\"}"])
    r = api.post(f"/api/threads/{thread_id}/done")
    assert r.status_code == 502 and "model unloaded" in r.json()["error"]
    assert api.get(f"/api/conversations/{conv['id']}").json()["threads"][0]["status"] == "open"


def test_a_reply_that_failed_before_its_tokens_were_counted_has_no_usage(api, upstream):
    conv = api.post("/api/conversations", json={}).json()
    upstream.turns.append(["data: {\"error\": \"model unloaded\"}"])
    send(api, f"/api/conversations/{conv['id']}/messages", "q")
    reply = api.get(f"/api/conversations/{conv['id']}").json()["messages"][-1]
    assert (reply["status"], reply["usage"]) == ("error", None)   # not "0 tok"


def test_anchor_quote_must_match_utf16_offsets(api, upstream):
    conv = api.post("/api/conversations", json={}).json()
    upstream.turns.append(ollama_text("🙂 smile"))
    reply_id = send(api, f"/api/conversations/{conv['id']}/messages", "q")[-1][1]["assistant_message_id"]
    url = f"/api/conversations/{conv['id']}/anchors"
    # The emoji is two UTF-16 code units, as in JavaScript: "smile" starts at 3.
    ok = api.post(url, json={"message_id": reply_id, "kind": "bookmark", "start": 3, "end": 8, "quote": "smile"})
    assert ok.status_code == 201
    bad = api.post(url, json={"message_id": reply_id, "kind": "bookmark", "start": 2, "end": 7, "quote": "smile"})
    assert bad.status_code == 400


def test_mutations_need_an_access_login(monkeypatch, upstream):
    monkeypatch.setattr(config, "ACCESS_AUD", "")
    import main
    with TestClient(main.app) as c:
        assert c.post("/api/conversations", json={}).status_code == 403
        assert c.get("/api/conversations").json() == {"conversations": []}


def test_openrouter_cap_refuses_before_any_request_and_spend_survives_a_restart(api, monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "or-test")
    monkeypatch.setattr(config, "OPENROUTER_MAX_USD_PER_DAY", 1.0)

    async def catalogue():
        return [{"id": "vendor/model", "name": "M", "prompt_usd_per_m": 1.0, "completion_usd_per_m": 1.0}]
    monkeypatch.setattr(openrouter, "_fetch_catalogue", catalogue)
    openrouter._cache.update(models=None, ts=0.0)

    def no_network():
        raise AssertionError("the model was called despite the cap")
    monkeypatch.setattr(models, "client_factory", no_network)

    # Earlier spend, written and closed: the check must read it from the file.
    db.run_sync(db.record_spend, "openrouter", "vendor/model", 0, 0, 0.9995)
    conv = api.post("/api/conversations", json={"mode": "openrouter", "model": "vendor/model"}).json()
    events = send(api, f"/api/conversations/{conv['id']}/messages", "hello")

    assert events[-2][0] == "error" and events[-2][1]["message"].startswith("Refused")
    assert events[-1][1]["status"] == "error"
    assert db.run_sync(db.spent_today_usd, "openrouter") == pytest.approx(0.9995)


def test_internal_tool_routes_need_an_open_run_from_inside(api):
    import apptools
    token = apptools.open_run(apptools.RunContext(1, None, 2))
    try:
        assert api.get("/internal/mcp/tools", headers={"x-bix-run-token": token}).status_code == 200
        assert api.get("/internal/mcp/tools", headers={"x-bix-run-token": "nope"}).status_code == 403
        assert api.get("/internal/mcp/tools", headers={"x-bix-run-token": token,
                                                       "cf-connecting-ip": "1.2.3.4"}).status_code == 403
        r = api.post("/internal/mcp/tool", headers={"x-bix-run-token": token},
                     json={"name": "nonexistent", "arguments": {}})
        assert r.json() == {"text": "Unknown tool: nonexistent", "is_error": True}
    finally:
        apptools.close_run(token)
    assert api.get("/internal/mcp/tools", headers={"x-bix-run-token": token}).status_code == 403


def test_main_context_follows_the_activated_version(api, upstream):
    conv = api.post("/api/conversations", json={}).json()
    upstream.turns.append(ollama_text("reply to ONE"))
    first = send(api, f"/api/conversations/{conv['id']}/messages", "question ONE")[0][1]
    upstream.turns.append(ollama_text("reply to TWO"))
    send(api, f"/api/messages/{first['id']}/edit", "question TWO")

    assert api.post(f"/api/messages/{first['id']}/activate").status_code == 200
    upstream.turns.append(ollama_text("next"))
    send(api, f"/api/conversations/{conv['id']}/messages", "follow-up")
    sent = str(upstream.requests[-1]["messages"])
    assert "question ONE" in sent and "reply to ONE" in sent and "TWO" not in sent
    main = [m["content"] for m in api.get(f"/api/conversations/{conv['id']}").json()["messages"]]
    assert main == ["question ONE", "reply to ONE", "follow-up", "next"]

    # A later edit makes its new version the active one again.
    upstream.turns.append(ollama_text("reply to THREE"))
    send(api, f"/api/messages/{first['id']}/edit", "question THREE")
    main = [m["content"] for m in api.get(f"/api/conversations/{conv['id']}").json()["messages"]]
    assert main == ["question THREE", "reply to THREE"]
