"""Context assembly: what the model sees on each kind of turn (the rules in
context.py's docstring), built on a real SQLite file."""
import pytest

import context
import db


@pytest.fixture
def conn():
    c = db.connect()
    yield c
    c.close()


def turn(conn, conv, thread, question, answer):
    u, a = db.start_turn(conn, conv, thread, question, "local", "m")
    db.finish_message(conn, a, content=answer, status="complete", error=None,
                      input_tokens=0, output_tokens=1, estimated=True)
    return u, a


def anchor(conn, conv, message_id, quote, kind="thread", body=None):
    text = db.get_message_row(conn, message_id)["content"]
    start = text.index(quote)
    return db.create_anchor(conn, conv, message_id=message_id, kind=kind, start=start,
                            end=start + len(quote), quote=quote, body=body)


def thread_on(conn, conv, message_id, quote):
    return anchor(conn, conv, message_id, quote)["thread"]["id"]


def everything(ctx):
    return ctx.system + "\n".join(m["content"] for m in ctx.messages)


def test_thread_turn_sees_main_only_up_to_its_anchor(conn):
    conv = db.create_conversation(conn, "local", "m")["id"]
    _, a1 = turn(conn, conv, None, "q1", "answer ALPHA")
    turn(conn, conv, None, "later question", "later answer")
    t = thread_on(conn, conv, a1, "ALPHA")
    turn(conn, conv, t, "why alpha?", "because")
    db.start_turn(conn, conv, t, "and then?", "local", "m")

    msgs = context.thread_context(conn, t).messages
    seen = everything(context.thread_context(conn, t))
    assert "answer ALPHA" in seen and "> ALPHA" in seen and "why alpha?" in seen
    assert "later question" not in seen and "later answer" not in seen
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"]
    assert msgs[-1]["content"] == "and then?"


def test_done_thread_folds_in_at_its_fold_point_and_not_before(conn):
    conv = db.create_conversation(conn, "local", "m")["id"]
    _, a1 = turn(conn, conv, None, "q1", "answer ALPHA BETA")
    t = thread_on(conn, conv, a1, "ALPHA")
    turn(conn, conv, t, "thread question", "thread answer")
    turn(conn, conv, None, "q2", "a2")
    db.mark_done(conn, t, "SUMMARY-X")          # folds after a2, the newest main message
    db.start_turn(conn, conv, None, "q3", "local", "m")

    msgs = context.main_context(conn, conv).messages
    assert [m["content"] for m in msgs[:4]] == ["q1", "answer ALPHA BETA", "q2", "a2"]
    fold = msgs[4]["content"]
    assert fold.index("thread question") < fold.index("thread answer") < fold.index("SUMMARY-X")
    assert fold.endswith("q3") and "> ALPHA" in fold

    # A thread anchored before the fold point doesn't see the folded thread.
    t2 = thread_on(conn, conv, a1, "BETA")
    db.start_turn(conn, conv, t2, "other", "local", "m")
    seen = everything(context.thread_context(conn, t2))
    assert "thread answer" not in seen and "SUMMARY-X" not in seen


def test_notes_and_bookmarks_never_reach_the_model(conn):
    conv = db.create_conversation(conn, "local", "m")["id"]
    _, a1 = turn(conn, conv, None, "q1", "answer ALPHA BETA")
    anchor(conn, conv, a1, "ALPHA", kind="note", body="SECRET-NOTE")
    anchor(conn, conv, a1, "BETA", kind="bookmark")
    t = thread_on(conn, conv, a1, "ALPHA BETA")
    db.start_turn(conn, conv, t, "thread q", "local", "m")
    db.start_turn(conn, conv, None, "q2", "local", "m")

    for ctx in (context.main_context(conn, conv), context.thread_context(conn, t)):
        assert "SECRET-NOTE" not in everything(ctx)


def test_compaction_replaces_covered_turns_with_its_summary(conn):
    conv = db.create_conversation(conn, "local", "m")["id"]
    _, a1 = turn(conn, conv, None, "old q", "old a")
    turn(conn, conv, None, "new q", "new a")
    conn.execute("INSERT INTO compactions (conversation_id, last_message_id, summary, created_at) "
                 "VALUES (?, ?, ?, ?)", (conv, a1, "EARLIER-SUMMARY", db.now()))
    db.start_turn(conn, conv, None, "q3", "local", "m")

    msgs = context.main_context(conn, conv).messages
    assert "EARLIER-SUMMARY" in msgs[0]["content"] and msgs[0]["content"].endswith("new q")
    assert "old q" not in everything(context.main_context(conn, conv))
    assert [m["content"] for m in msgs[1:]] == ["new a", "q3"]


def test_edit_makes_a_new_version_and_anchors_stay_on_the_old_one(conn):
    conv = db.create_conversation(conn, "local", "m")["id"]
    q1, a1 = turn(conn, conv, None, "first try", "reply ALPHA")
    t = thread_on(conn, conv, a1, "ALPHA")
    turn(conn, conv, t, "thread q", "thread a")
    anchor(conn, conv, a1, "reply", kind="note", body="n")

    q1b, a1b = db.start_edit(conn, q1, "second try", "local", "m")
    db.finish_message(conn, a1b, content="new reply", status="complete", error=None,
                      input_tokens=0, output_tokens=1, estimated=True)

    full = db.conversation_full(conn, conv)
    main_ids = [m["id"] for m in full["messages"] if m["thread_id"] is None]
    assert main_ids == [q1b, a1b]
    assert {a["message_id"] for a in full["anchors"]} == {a1}
    assert all(a["active"] is False for a in full["anchors"])
    assert [v["id"] for v in db.versions(conn, q1b)["versions"]] == [q1, q1b]

    db.start_turn(conn, conv, None, "next", "local", "m")
    main_seen = everything(context.main_context(conn, conv))
    assert "second try" in main_seen and "first try" not in main_seen
    # The old thread still talks about the old version.
    db.start_turn(conn, conv, t, "more", "local", "m")
    thread_seen = everything(context.thread_context(conn, t))
    assert "reply ALPHA" in thread_seen and "second try" not in thread_seen


def test_nested_thread_sees_its_parent_only_up_to_its_anchor(conn):
    conv = db.create_conversation(conn, "local", "m")["id"]
    _, a1 = turn(conn, conv, None, "q1", "answer ALPHA")
    t1 = thread_on(conn, conv, a1, "ALPHA")
    _, t1a1 = turn(conn, conv, t1, "t1 first", "t1 reply GAMMA")
    turn(conn, conv, t1, "t1 second", "t1 later")
    t2 = thread_on(conn, conv, t1a1, "GAMMA")
    db.start_turn(conn, conv, t2, "t2 question", "local", "m")

    seen = everything(context.thread_context(conn, t2))
    assert seen.index("answer ALPHA") < seen.index("t1 reply GAMMA") < seen.index("> GAMMA") \
        < seen.index("t2 question")
    assert "t1 second" not in seen and "t1 later" not in seen
