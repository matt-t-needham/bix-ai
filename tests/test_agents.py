"""Agents in a Pro reply, through the real routes with a fake CLI: whose text goes where, the
anchors, every way an agent can end, what later turns see, and what the MCP tools show.

The streams in fixtures/cli/ are real runs (CLI 2.1.345), cut down to the fields the app reads;
the hand-written ones copy their shapes."""
import asyncio
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import access
import apptools
import config
import context
import db
import model_admin
import models
import protools
import turns
from sse import with_keepalive
from tests.fakes import FakeClient, ollama_text, parse_sse
from tests.test_pro import INIT, FakeProc, delta, spawner

CLI = Path(__file__).parent / "fixtures" / "cli"
PRO = {"mode": "pro", "model": "claude-sonnet-5-5"}
RESULT = {"type": "result", "is_error": False, "usage": {"input_tokens": 100, "output_tokens": 10}}


# ── Stream pieces ─────────────────────────────────────────────────────────────

def recorded(name):
    return [json.loads(line) for line in (CLI / name).read_text().splitlines()]


def block(kind, edge="start"):
    return {"type": "stream_event", "event": {"type": f"content_block_{edge}", "index": 0,
                                              "content_block": {"type": kind}}}


def starts(key, title, brief="the brief", by=None):
    event = {"type": "system", "subtype": "task_started", "task_id": f"task-{key}", "tool_use_id": key,
             "description": title, "subagent_type": "general-purpose", "prompt": brief}
    return event | ({"parent_task_id": f"task-{by}"} if by else {})


_message_ids = iter(range(10**6))


def says(key, text, **extra):
    """One whole message from an agent, or from the reply itself when key is None."""
    return {"type": "assistant", "parent_tool_use_id": key, "message": {
        "id": f"m{next(_message_ids)}", "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": text}],
        "usage": {"input_tokens": 7, "output_tokens": 1}}, **extra}


def ends(key, status="completed", summary=""):
    return {"type": "system", "subtype": "task_notification", "task_id": f"task-{key}",
            "tool_use_id": key, "status": status, "summary": summary}


# ── Driving the app ───────────────────────────────────────────────────────────

@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(access, "allowed", lambda _request: True)
    import main
    with TestClient(main.app, client=("127.0.0.1", 50000)) as c:
        yield c


def cli(monkeypatch, lines, **proc):
    """The next Pro reply gets these events from the CLI. Returns the fake process."""
    fake: dict = {}

    async def spawn(*cmd, **kw):
        fake["proc"] = FakeProc([INIT, *lines], **proc)
        return await spawner(fake["proc"], fake)(*cmd, **kw)
    monkeypatch.setattr(models, "pro_spawn", spawn)
    return fake


def ask(api, conv=None, path=None):
    conv = conv or api.post("/api/conversations", json=PRO).json()["id"]
    r = api.post(path or f"/api/conversations/{conv}/messages", json={"content": "q", **PRO})
    assert r.status_code == 200, r.text
    return conv, parse_sse(r.text)


def stored(api, conv):
    """(reply text, {agent title: thread with its two messages}), with every anchor checked."""
    full = api.get(f"/api/conversations/{conv}").json()
    by_id = {m["id"]: m for m in full["messages"]}
    for a in full["anchors"]:
        source = by_id[a["message_id"]]["content"].encode("utf-16-le")
        assert source[2 * a["start"]:2 * a["end"]].decode("utf-16-le") == a["quote"]
    threads = {t["agent_title"]: t | {"messages": [m for m in full["messages"] if m["thread_id"] == t["id"]]}
               for t in full["threads"]}
    reply = [m for m in full["messages"] if m["thread_id"] is None and m["role"] == "assistant"][-1]
    return reply["content"], threads


# ── Whose text goes where ─────────────────────────────────────────────────────

def test_a_recorded_run_with_a_nested_agent_and_a_page_lookup(api, monkeypatch):
    lines = recorded("nested_and_lookup.jsonl")
    cli(monkeypatch, lines)
    conv, events = ask(api)
    reply, threads = stored(api, conv)

    assert set(threads) == {"Two weather poems", "Rain poem", "Snow poem"}   # the lookup isn't one
    outer, rain = threads["Two weather poems"], threads["Rain poem"]
    assert outer["parent_thread_id"] is None and rain["parent_thread_id"] == outer["id"]
    assert {(t["agent_state"], t["status"]) for t in threads.values()} == {("done", "done")}
    assert ("status", {"message": "Looking up example.com"}) in events

    brief, answer = rain["messages"]
    assert brief["content"].startswith("Write a two-line poem about rain")
    assert answer["content"] == rain["summary"] == (
        "Rain taps softly on the windowpane,\nwashing the gray world clean again.")
    # The outer agent's text holds both title lines, but its answer is only its last message.
    assert "\n\nRain poem\n\nSnow poem\n\n" in outer["messages"][1]["content"]
    assert outer["summary"].startswith("I started both agents together")
    everything = reply + "".join(t["messages"][1]["content"] for t in threads.values())
    assert "hand-back" not in everything and "Base directory for this skill" not in everything
    assert "I started both agents" not in reply

    # Every input token the CLI reports for the whole run is on exactly one row.
    total = sum(v for m in lines[-1]["modelUsage"].values() for k, v in m.items()
                if k in ("inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens"))
    rows = db.run_sync(lambda c: c.execute("SELECT input_tokens FROM spend").fetchall())
    assert len(rows) == 4 and sum(r["input_tokens"] for r in rows) == total


def test_a_refused_start_leaves_no_thread_and_no_line(api, monkeypatch):
    cli(monkeypatch, recorded("refused_start.jsonl")[1:])
    conv, _ = ask(api)
    _, threads = stored(api, conv)
    assert set(threads) == {"Spawn two haiku agents", "Haiku about rain"}
    outer = threads["Spawn two haiku agents"]["messages"][1]["content"]
    assert outer.startswith("Haiku about rain\n\n") and "Haiku about snow" not in outer


def test_interleaved_agents_keep_to_their_threads_and_lines_wait_for_the_sentence(api, monkeypatch):
    cli(monkeypatch, [
        block("text"), delta("Off it goes 🚀. I'll ask"),
        starts("a", "Check *Go* 🦫"), says("a", "A one"),     # while the reply is in mid-sentence
        delta(" two agents."), block("text", "stop"),
        starts("b", "Check Rust"), says("b", "B one"), says("a", "A two"), says("b", "B two"),
        ends("b"), ends("a"),
        block("text"), delta("Both"), delta(" are done."), block("text", "stop"), RESULT])
    conv, events = ask(api)
    reply, threads = stored(api, conv)

    assert reply == ("Off it goes 🚀. I'll ask two agents.\n\nCheck \\*Go\\* 🦫\n\nCheck Rust"
                     "\n\nBoth are done.")
    a, b = threads["Check *Go* 🦫"], threads["Check Rust"]
    assert a["messages"][1]["content"] == "A one\n\nA two" and a["summary"] == "A two"
    assert b["messages"][1]["content"] == "B one\n\nB two" and b["summary"] == "B two"
    assert a["messages"][1]["model"] == "claude-haiku-5-5"

    # A client that only follows the stream ends up with the same text in the same places.
    seen = {events[1][1]["id"]: ""}
    for name, data in events:
        if name == "agent_started":
            assert seen[data["anchor"]["message_id"]].endswith(data["anchor"]["quote"])
            seen[data["messages"][1]["id"]] = ""
        elif name == "text":
            seen[events[1][1]["id"]] += data["text"]
        elif name == "agent_event" and data["event"] == "text":
            seen[data["message_id"]] += data["data"]["text"]
    assert list(seen.values()) == [reply, a["messages"][1]["content"], b["messages"][1]["content"]]


# ── How agents end ────────────────────────────────────────────────────────────

def test_one_failed_agent_doesnt_fail_the_reply_and_later_turns_hear_why(api, monkeypatch):
    cli(monkeypatch, [
        says(None, "Two agents."), starts("a", "Good one", "SECRET-BRIEF"), starts("b", "Bad one"),
        starts("c", "Inner one", by="a"), says("c", "INNER-ANSWER"), ends("c"),
        says("a", "Forty-two."), ends("a"),
        says("b", "API Error: 500", error="server_error"), ends("b", "failed", "agent failed"),
        says(None, "One of them worked."), RESULT])
    conv, events = ask(api)
    assert events[-1][1]["status"] == "complete"
    reply, threads = stored(api, conv)
    bad = threads["Bad one"]
    assert (bad["agent_state"], bad["summary"]) == ("failed", None)
    assert (bad["messages"][1]["status"], bad["messages"][1]["error"]) == ("error", "API Error: 500")

    fake = cli(monkeypatch, [says(None, "ok"), RESULT])
    ask(api, conv)
    seen = fake["proc"].stdin.data.decode()
    assert "An agent was asked: Good one. It answered: Forty-two." in seen
    assert "An agent was asked: Bad one. It failed, so there is no answer. The error: API Error: 500" in seen
    assert seen.index("One of them worked.") < seen.index("An agent was asked")
    assert "aren't shown here" in seen
    assert "SECRET-BRIEF" not in seen and "INNER-ANSWER" not in seen

    # A thread on the reply that started them sees the same; one on an agent's own reply
    # reads that agent's brief as well.
    started_by = threads["Good one"]["folded_after_message_id"]
    own_reply = threads["Good one"]["messages"][1]["id"]

    def context_on(message_id, quote):
        def build(conn):
            text = db.get_message_row(conn, message_id)["content"]
            at = text.index(quote)
            made = db.create_anchor(conn, conv, message_id=message_id, kind="thread", start=at,
                                    end=at + len(quote), quote=quote, body=None)
            db.start_turn(conn, conv, made["thread"]["id"], "why?", "local", "m")
            return made, str(context.thread_context(conn, made["thread"]["id"]).messages)
        return db.run_sync(build)
    assert "It answered: Forty-two." in context_on(started_by, "worked")[1]
    nested, seen = context_on(own_reply, "Forty-two")
    assert nested["thread"]["parent_thread_id"] == threads["Good one"]["id"]
    assert nested["thread"]["agent_title"] is None and "SECRET-BRIEF" in seen


@pytest.mark.parametrize("seconds,proc,state,error", [
    (60, {"returncode": 1, "stderr": b"boom"}, "failed", "boom"),
    (0.3, {"hang": True}, "stopped", "Stopped: the reply ran past"),
])
def test_a_reply_that_breaks_off_ends_its_agents_first(api, monkeypatch, seconds, proc, state, error):
    monkeypatch.setattr(config, "PRO_MAX_SECONDS", seconds)
    cli(monkeypatch, [starts("a", "Outer"), says("a", "so far"), starts("b", "Inner", by="a")], **proc)
    conv, events = ask(api)
    assert [name for name, _ in events[-4:]] == ["agent_finished", "agent_finished", "error", "done"]
    assert events[-2][1]["message"].startswith(error) and events[-1][1]["status"] == "error"
    _, threads = stored(api, conv)
    assert {t["agent_state"] for t in threads.values()} == {state}
    assert threads["Outer"]["messages"][1]["content"] == "so far\n\nInner"


def test_a_disconnect_stops_running_agents_and_keeps_their_text(api, monkeypatch):
    fake = cli(monkeypatch, [says(None, "Here goes."), starts("a", "Finished"), says("a", "A"), ends("a"),
                             starts("b", "Cut off"), says("b", "half an ans")], hang=True)
    conv = api.post("/api/conversations", json=PRO).json()["id"]
    user_id, reply_id = db.run_sync(db.start_turn, conv, None, "q", *PRO.values())

    async def client_leaves():
        gone = asyncio.Event()

        async def read():
            async for chunk in with_keepalive(turns.stream_reply(
                    conv_id=conv, thread_id=None, user_id=user_id, reply_id=reply_id, **PRO), 15):
                if "half an ans" in chunk:
                    gone.set()
        reader = asyncio.create_task(read())
        await gone.wait()
        await asyncio.sleep(0.05)   # now waiting for the CLI's next line
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
    asyncio.run(client_leaves())

    reply, threads = stored(api, conv)
    assert reply == "Here goes.\n\nFinished\n\nCut off" and fake["proc"].signals == ["TERM"]
    assert threads["Finished"]["agent_state"] == "done"
    cut = threads["Cut off"]
    assert (cut["agent_state"], cut["status"], cut["summary"]) == ("stopped", "done", None)
    assert cut["messages"][1]["content"] == "half an ans" and cut["messages"][1]["status"] == "error"


def test_no_reply_without_the_plugin_that_guards_page_lookups(api, monkeypatch):
    fake = cli(monkeypatch, [says(None, "unguarded"), RESULT])
    monkeypatch.setitem(INIT, "plugins", [{"name": "something-else"}])
    _, events = ask(api)
    assert [name for name, _ in events[2:]] == ["error", "done"] and fake["proc"].returncode is not None


# ── Storage ───────────────────────────────────────────────────────────────────

OLD_TABLES = """
CREATE TABLE anchors (
    id              INTEGER PRIMARY KEY,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    message_id      INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    start_offset    INTEGER NOT NULL,
    end_offset      INTEGER NOT NULL,
    quote           TEXT NOT NULL,
    kind            TEXT NOT NULL CHECK (kind IN ('thread', 'note', 'bookmark', 'questions')),
    body            TEXT,
    created_at      TEXT NOT NULL
);
CREATE TABLE threads (
    id                      INTEGER PRIMARY KEY,
    conversation_id         INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    anchor_id               INTEGER NOT NULL REFERENCES anchors(id) ON DELETE CASCADE,
    parent_thread_id        INTEGER REFERENCES threads(id) ON DELETE CASCADE,
    status                  TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'done')),
    summary                 TEXT,
    folded_after_message_id INTEGER REFERENCES messages(id) ON DELETE SET NULL,
    created_at              TEXT NOT NULL,
    done_at                 TEXT
);
INSERT INTO threads (id, conversation_id, anchor_id, created_at) VALUES (1, 1, 1, 'then');
"""


def test_startup_migrates_the_live_database_and_stops_leftover_agents(monkeypatch):
    path = db.db_path()
    path.parent.mkdir(parents=True)
    old = sqlite3.connect(path)
    old.executescript(OLD_TABLES)   # everything else is unchanged, and made on first connect
    old.close()

    def before(conn):
        conv = db.create_conversation(conn, *PRO.values())["id"]
        _, reply = db.start_turn(conn, conv, None, "q", *PRO.values())
        db.finish_message(conn, reply, content="old reply", status="complete", error=None,
                          input_tokens=0, output_tokens=0, estimated=False)
        for i, kind, body in (1, "thread", None), (2, "note", "mine"):
            conn.execute("INSERT INTO anchors VALUES (?, 1, ?, 0, 3, 'old', ?, ?, 'then')", (i, reply, kind, body))
    db.run_sync(before)

    monkeypatch.setattr(access, "allowed", lambda _request: True)
    import main
    with TestClient(main.app) as api:
        full = api.get("/api/conversations/1").json()
        thread, = full["threads"]
        assert [(a["name"], a["body"]) for a in full["anchors"]] == [("old", None), ("old (2)", "mine")]
        assert (thread["id"], thread["status"], thread["agent_title"]) == (1, "open", None)

    def agent_is_running(conn):
        _, reply = db.start_turn(conn, 1, None, "q2", *PRO.values())
        db.start_agent(conn, reply_id=reply, reply_text="Hi.\n\nJob", title="Job", title_line="Job", brief="b")
    db.run_sync(agent_is_running)
    with TestClient(main.app) as api:   # the app is killed and starts again
        reply, threads = stored(api, 1)
        names = [a["name"] for a in api.get("/api/conversations/1").json()["anchors"]]
    assert names[:2] == ["old", "old (2)"]   # the second startup names nothing again
    assert reply == "Hi.\n\nJob"
    assert (threads["Job"]["agent_state"], threads["Job"]["status"]) == ("stopped", "done")
    assert threads["Job"]["folded_after_message_id"] == threads["Job"]["messages"][0]["id"] - 1


@pytest.mark.parametrize("state", ["running", "done"])
def test_an_agents_thread_is_read_only(api, state):
    def make(conn):
        conv = db.create_conversation(conn, *PRO.values())["id"]
        _, reply = db.start_turn(conn, conv, None, "q", *PRO.values())
        made = db.start_agent(conn, reply_id=reply, reply_text="Job", title="Job", title_line="Job", brief="b")
        if state == "done":
            db.finish_agent(conn, made["thread"]["id"], "done", "answer")
        return made
    made = db.run_sync(make)
    thread, brief = made["thread"]["id"], made["messages"][0]["id"]
    for path in (f"threads/{thread}/messages", f"messages/{brief}/edit", f"messages/{brief}/activate",
                 f"threads/{thread}/done"):
        r = api.post(f"/api/{path}", json={"content": "x"})
        assert r.status_code == 409 and "agent" in r.json()["error"], path


# ── The MCP tools ─────────────────────────────────────────────────────────────

@pytest.fixture
def two_conversations():
    """Conversation 1 with an agent, a note and a bookmark; conversation 2 with an agent."""
    def make(conn, brief):
        conv = db.create_conversation(conn, *PRO.values())["id"]
        _, reply = db.start_turn(conn, conv, None, "q", *PRO.values())
        made = db.start_agent(conn, reply_id=reply, reply_text="Job", title="Job", title_line="Job", brief=brief)
        agent_reply = made["messages"][1]["id"]
        db.finish_message(conn, agent_reply, content="Job done", status="complete", error=None,
                          input_tokens=0, output_tokens=0, estimated=False)
        db.finish_agent(conn, made["thread"]["id"], "done", "Job done")
        for kind in ("note", "bookmark"):
            db.create_anchor(conn, conv, message_id=agent_reply, kind=kind, start=0, end=3, quote="Job",
                             body=f"NOTE-{conv}")
        return conv, made["thread"]["id"]
    return db.run_sync(make, "use 31.7 cents"), db.run_sync(make, "OTHER-BRIEF")


def test_mcp_tools_show_this_conversation_only(api, two_conversations):
    (conv, thread), (_, other) = two_conversations
    token = apptools.open_run(apptools.RunContext(conv, None, 1, "claude-sonnet-5-5", 3))

    def call(name, **arguments):
        r = api.post("/internal/mcp/tool", headers={"x-bix-run-token": token},
                     json={"name": name, "arguments": arguments}).json()
        assert "NOTE-2" not in r["text"] and "OTHER-BRIEF" not in r["text"]
        return r["text"], r["is_error"]
    try:
        listed, failed = call("list_threads")
        assert not failed and f"thread {thread}:" in listed and f"thread {other}:" not in listed
        assert 'Agent "Job" (done)' in listed and 'Note "Job (2)"' in listed and "NOTE-1" in listed
        assert "use 31.7 cents" not in listed   # a brief is for read_thread only
        text, failed = call("read_thread", thread=thread)
        assert not failed and "use 31.7 cents" in text and "Job done" in text
        for bad in ({"thread": other}, {"thread": 999}, {"thread": str(thread)}, {"thread": True}, {},
                    {"thread": thread, "conversation": 2}):
            assert call("read_thread", **bad)[1] is True, bad
        can, _ = call("capabilities")
        assert "Agents at once: 3" in can and "Sonnet 5.5" in can and "a shell" in can
    finally:
        apptools.close_run(token)


def test_other_modes_are_not_offered_the_pro_tools(api, monkeypatch, two_conversations):
    (conv, thread), _ = two_conversations
    upstream = FakeClient([ollama_text("ok")])
    monkeypatch.setattr(models, "client_factory", lambda: upstream)

    async def allowed(_model):
        return True
    monkeypatch.setattr(model_admin, "is_allowed_local_model", allowed)
    api.post(f"/api/conversations/{conv}/messages", json={"content": "q", "mode": "local", "model": "m"})
    assert not upstream.requests[0].get("tools")
    run = apptools.RunContext(conv, None, 1)
    assert asyncio.run(apptools.execute(run, "read_thread", {"thread": thread})).is_error is True
    assert {t["name"] for t in protools.tool_list()} == {"capabilities", "list_threads", "read_thread"}


# ── The guard on page lookups ─────────────────────────────────────────────────

@pytest.mark.parametrize("url,allowed", [
    ("https://1.1.1.1/page?x=1", True),
    ("https://[2606:4700:4700::1111]/", True),
    ("http://127.0.0.1:8000/healthz", False),
    ("http://localhost:8000/", False),                   # resolved, not matched by name
    ("http://2130706433/", False),                       # 127.0.0.1 as one number
    ("http://172.17.0.1:11434/", False),
    ("http://192.168.0.47:3010/", False),
    ("http://169.254.169.254/latest", False),
    ("http://[::ffff:127.0.0.1]/", False),
    ("http://127.0.0.1\\@1.1.1.1/", False),              # browsers and Python disagree on the host
    ("http://1.1.1.1@127.0.0.1/", False),
    ("http://no-such-host.invalid/", False),
    ("file:///etc/passwd", False),
    (None, False),
])
def test_only_public_addresses_can_be_fetched(url, allowed):
    hook = config.PRO_PLUGIN_DIR / "hooks" / "public_only.py"
    r = subprocess.run([sys.executable, "-I", str(hook)], text=True, capture_output=True,
                       input=json.dumps({"tool_name": "WebFetch", "tool_input": {"url": url}}))
    # 2 is the only exit code the CLI takes as "no".
    assert r.returncode == (0 if allowed else 2)
    assert allowed or r.stderr.startswith("Blocked by ai.Bix")


def test_the_guard_blocks_when_it_cannot_read_the_request():
    hook = config.PRO_PLUGIN_DIR / "hooks" / "public_only.py"
    r = subprocess.run([sys.executable, "-I", str(hook)], text=True, capture_output=True, input="not json")
    assert r.returncode == 2
