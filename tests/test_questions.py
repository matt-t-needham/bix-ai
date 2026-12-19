"""Question lists: what counts as a question, and the life of one through the real routes
(asked, shown to the model, marked answered, overridden, reopened by an edit)."""
import asyncio

import pytest
from fastapi.testclient import TestClient

import access
import apptools
import context
import db
import model_admin
import models
import protools
import questions
from streaming.events import ProviderError
from tests.fakes import FakeClient, ollama_text, parse_sse
from tests.test_guardrail import run as run_provider
from tests.test_guardrail import tool_turn


@pytest.mark.parametrize("reply,asked", [
    ("First, some context. What's your budget? And is it fixed?", ["What's your budget?", "And is it fixed?"]),
    ("1. **Scope:** which rooms?\n   - the kitchen\n2. [ ] When do you start?",
     ["**Scope:** which rooms?", "When do you start?"]),
    ("Do you want the\nlonger one?", ["Do you want the longer one?"]),       # soft-wrapped
    ("**Which one?** Both work.", ["**Which one?**"]),
    ("Version 3.5 or e.g. 4.0, which is it?!", ["Version 3.5 or e.g. 4.0, which is it?!"]),
    ("She asked \"why?\" and left.", []),                                    # inside a sentence
    ("Use `a ? b : c` or `x?`. See https://a.com/?q=1 and [this](https://a.com/b?)", []),
    ("Have you read https://a.com/b?c=d?", ["Have you read https://a.com/b?c=d?"]),
    ("```js\nok? yes\n```\n\n~~~\n```\nwhy?\n~~~", []),
    ("## Why tomatoes?\n\n> Is this quoted?\n\n| Which? | Why? |\n|---|---|", []),
])
def test_what_counts_as_a_question(reply, asked):
    found = questions.find(reply)
    assert [q.text for q in found] == asked
    assert all(" ".join(reply[q.start:q.end].split()) == q.text for q in found)


# ── Through the app ───────────────────────────────────────────────────────────

ASKS = "🙂 Happy to help. Which room is it? What's the budget?"


@pytest.fixture
def upstream(monkeypatch):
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


def send(api, path, content):
    r = api.post(path, json={"content": content})
    assert r.status_code == 200, r.text
    events = parse_sse(r.text)
    assert events[-1][1]["status"] == "complete", events
    return events


def asked(api, upstream, reply=ASKS):
    """A chat whose first reply is `reply`. Returns its messages route and the whole chat."""
    conv = api.post("/api/conversations", json={}).json()["id"]
    upstream.turns.append(ollama_text(reply))
    path = f"/api/conversations/{conv}/messages"
    send(api, path, "Help me paint")
    return conv, path, full(api, conv)


def full(api, conv):
    return api.get(f"/api/conversations/{conv}").json()


def states(api, conv):
    return [(q["state"], q["answered_by"]) for q in full(api, conv)["question_items"]]


def test_the_model_marks_an_answer_and_an_edit_of_that_answer_reopens_it(api, upstream):
    conv, path, chat = asked(api, upstream)
    [anchor], [room, budget] = chat["anchors"], chat["question_items"]
    assert (anchor["kind"], anchor["start"]) == ("questions", 18)   # UTF-16: the emoji is two units
    assert anchor["quote"] == "Which room is it? What's the budget?"
    assert (room["text"], budget["text"]) == ("Which room is it?", "What's the budget?")
    assert "tools" not in upstream.requests[0]   # nothing was open yet

    upstream.turns += [tool_turn("mark_question_answered", f'{{"id": {room["id"]}}}'),
                       ollama_text("The kitchen, then.")]
    answer = send(api, path, "The kitchen")[0][1]
    system = upstream.requests[1]["messages"][0]["content"]
    assert f"id {room['id']}: Which room is it?" in system and f"id {budget['id']}:" in system
    assert states(api, conv) == [("answered", "model"), ("open", None)]
    assert full(api, conv)["question_items"][0]["answered_in_message_id"] == answer["id"]

    # Only the open one is put to the model again, until the answer is replaced.
    upstream.turns.append(ollama_text("Fine."))
    send(api, path, "Go on")
    system = upstream.requests[-1]["messages"][0]["content"]
    assert "Which room" not in system and "What's the budget?" in system
    upstream.turns.append(ollama_text("All right."))
    send(api, f"/api/messages/{answer['id']}/edit", "Not sure yet")
    assert "Which room" in upstream.requests[-1]["messages"][0]["content"]
    assert states(api, conv) == [("open", None), ("open", None)]


def test_the_user_overrides_the_model_both_ways(api, upstream):
    conv, _, chat = asked(api, upstream)
    room = chat["question_items"][0]["id"]
    reply = chat["messages"][-1]["id"]
    db.run_sync(db.model_answered, room, reply)
    assert states(api, conv)[0] == ("answered", "model")
    assert api.patch(f"/api/questions/{room}", json={"state": "open"}).json()["state"] == "open"

    assert api.patch(f"/api/questions/{room}", json={"state": "answered"}).json()["answered_by"] == "user"
    db.run_sync(db.model_answered, room, reply)   # a reply that was already running
    assert states(api, conv)[0] == ("answered", "user")
    assert api.patch(f"/api/questions/{room}", json={"state": "maybe"}).status_code == 400
    assert api.patch("/api/questions/999", json={"state": "open"}).status_code == 404


def test_a_run_can_only_mark_the_questions_it_was_shown(api, upstream):
    _, _, chat = asked(api, upstream)
    other, _, other_chat = asked(api, upstream)
    mine, theirs = chat["question_items"][0]["id"], other_chat["question_items"][0]["id"]
    run = apptools.RunContext(chat["conversation"]["id"], None, chat["messages"][-1]["id"],
                              questions=frozenset({mine}))
    for bad in ({"id": theirs}, {"id": str(mine)}, {"id": True}, {}):
        assert asyncio.run(protools.execute(run, "mark_question_answered", bad))[1] is True, bad
    assert states(api, other)[0] == ("open", None)
    assert asyncio.run(protools.execute(run, "mark_question_answered", {"id": mine}))[1] is False
    assert "mark_question_answered" in {t["name"] for t in protools.tool_list(run)}


def test_a_thread_is_shown_the_questions_up_to_its_passage_and_its_own(api, upstream):
    conv, path, chat = asked(api, upstream)
    reply = chat["messages"][-1]["id"]
    upstream.turns.append(ollama_text("Matt or gloss? Any deadline?"))
    send(api, path, "Go on")
    start = len("🙂 Happy to help. ".encode("utf-16-le")) // 2
    thread = api.post(f"/api/conversations/{conv}/anchors", json={
        "message_id": reply, "kind": "thread", "start": start, "end": start + 17,
        "quote": "Which room is it?"}).json()["thread"]["id"]
    upstream.turns.append(ollama_text("North facing? Big windows?"))
    send(api, f"/api/threads/{thread}/messages", "Does it matter?")

    ctx = db.run_sync(context.thread_context, thread)
    assert "Which room is it?" in ctx.system and "Big windows?" in ctx.system
    assert "Any deadline?" not in ctx.system
    # The main thread doesn't take on questions asked in a side thread.
    assert "Big windows?" not in db.run_sync(context.main_context, conv).system


def test_one_question_is_not_a_list_and_an_agents_title_is_not_a_question(api):
    def make(conn):
        conv = db.create_conversation(conn, "pro", "m")["id"]
        _, reply = db.start_turn(conn, conv, None, "q", "pro", "m")
        text = "Is blue fine?\n\nWhich paint lasts?"
        db.start_agent(conn, reply_id=reply, reply_text=text, title="Which paint lasts?",
                       title_line="Which paint lasts?", brief="b")
        db.finish_message(conn, reply, content=text + "\n\nDone.", status="complete", error=None,
                          input_tokens=0, output_tokens=1, estimated=False)
        db.add_questions(conn, reply)
        return conv
    assert full(api, db.run_sync(make))["question_items"] == []


def test_a_model_that_takes_no_tools_still_answers():
    class Refuses(FakeClient):
        def stream(self, method, url, **kwargs):
            refused = "tools" in kwargs["json"]
            self.status_code = 400 if refused else 200
            return super().stream(method, url, **kwargs)
    client = Refuses([[], ollama_text("Plain answer.")],
                     body=b'{"error": {"message": "registry/m does not support tools"}}')
    _, events = run_provider(client)
    assert not any(isinstance(e, ProviderError) for e in events)
    assert events[-1].assistant["content"] == [{"type": "text", "text": "Plain answer."}]
