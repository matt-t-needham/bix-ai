"""Context assembly: what the model sees on each kind of turn (the rules in
context.py's docstring), built on a real SQLite file."""
import pytest

import context
import db
import outline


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
    assert "thread answer" not in seen and seen.count("SUMMARY-X") == 1   # only its line in the map


def test_every_turn_gets_the_map_of_branches_and_notes(conn):
    conv = db.create_conversation(conn, "local", "m")["id"]
    _, a1 = turn(conn, conv, None, "What should I plant?", "Tomatoes and **basil**. Mint too.")
    toms = thread_on(conn, conv, a1, "Tomatoes")
    _, t1 = turn(conn, conv, toms, "which kind?", "Cherry ones")
    anchor(conn, conv, t1, "Cherry", kind="note", body="ask Kim\nby Friday")
    anchor(conn, conv, a1, "**basil**", kind="note", body="buy seeds")
    anchor(conn, conv, a1, "Mint", kind="bookmark")
    herbs = thread_on(conn, conv, a1, "**basil**")
    turn(conn, conv, herbs, "indoors?", "On a sill")
    db.mark_done(conn, herbs, "Keep it on a sill.")
    db.start_turn(conn, conv, None, "main question", "local", "m")
    db.start_turn(conn, conv, toms, "thread question", "local", "m")

    ctx = context.main_context(conn, conv)
    last = ctx.messages[-1]["content"]
    assert last.endswith("main question") and "[Map" not in everything(ctx).replace(last, "")
    tree = last[last.index("[Map"):last.index("[End of the map")].splitlines()
    assert tree[1:] == [
        "Main thread (you are replying here)",
        '- Thread "Tomatoes" (open)',
        '  Made on "Tomatoes", in the reply to "What should I plant?"',
        "  The assistant last said: Cherry ones",
        "  The user last said: thread question",
        '  - Note "Cherry"',
        '    Made on "Cherry", in the reply to "which kind?"',
        "    The note says: ask Kim",
        "    by Friday",
        '- Note "basil"',
        '  Made on "**basil**", in the reply to "What should I plant?"',
        "  The note says: buy seeds",
        '- Thread "basil (2)" (closed)',
        '  Made on "**basil**", in the reply to "What should I plant?"',
        "  Summary: Keep it on a sill.",
        '- Bookmark "Mint"',
        '  Made on "Mint", in the reply to "What should I plant?"']

    # In a thread: the same map from there, and still no later main messages.
    ctx = context.thread_context(conn, toms)
    last = ctx.messages[-1]["content"]
    assert last.endswith("thread question") and 'Thread "Tomatoes" (open; you are replying here)' in last
    assert "buy seeds" in last and "main question" not in everything(ctx) and "indoors?" not in everything(ctx)


def test_no_map_while_there_is_nothing_to_show(conn):
    conv = db.create_conversation(conn, "local", "m")["id"]
    db.start_turn(conn, conv, None, "hi", "local", "m")
    assert context.main_context(conn, conv).messages == [{"role": "user", "content": "hi"}]


def test_a_thread_hears_of_later_anchors_but_never_gets_later_main_messages(conn):
    conv = db.create_conversation(conn, "local", "m")["id"]
    _, a1 = turn(conn, conv, None, "q1", "answer ALPHA")
    t = thread_on(conn, conv, a1, "ALPHA")
    _, a2 = turn(conn, conv, None, "LATER question", "LATER answer with GAMMA")
    anchor(conn, conv, a2, "GAMMA", kind="bookmark")
    db.start_turn(conn, conv, t, "why alpha?", "local", "m")

    seen = everything(context.thread_context(conn, t))
    start, end = seen.index("[Map"), seen.index("[End of the map")
    assert 'Bookmark "GAMMA"' in seen[start:end] and 'in the reply to "LATER question"' in seen[start:end]
    assert "LATER" not in seen[:start] + seen[end:]


def test_earlier_messages_stay_the_same_from_one_turn_to_the_next(conn):
    """So a prompt cache covers them: the map, which changes, is only ever in the latest message."""
    conv = db.create_conversation(conn, "local", "m")["id"]
    _, a1 = turn(conn, conv, None, "q1", "answer ALPHA BETA")
    anchor(conn, conv, a1, "ALPHA", kind="bookmark")
    _, a2 = db.start_turn(conn, conv, None, "q2", "local", "m")
    first = context.main_context(conn, conv)
    db.finish_message(conn, a2, content="a2", status="complete", error=None,
                      input_tokens=0, output_tokens=1, estimated=True)
    anchor(conn, conv, a1, "BETA", kind="note", body="changes the map")
    db.start_turn(conn, conv, None, "q3", "local", "m")
    second = context.main_context(conn, conv)

    assert "[Map" in first.messages[-1]["content"] and 'Note "BETA"' in second.messages[-1]["content"]
    assert second.system == first.system
    assert second.messages[:len(first.messages) - 1] == first.messages[:-1]


def test_a_map_exactly_at_the_limit_is_shown_whole():
    def notes(last: int) -> list[outline.Item]:
        return [outline.Item(kind="note", name=f"n{i}", quote="q", source="s", replaced=False,
                             note="x" * (last if i == 9 else 1_700)) for i in range(10)]
    size = 1 + outline.MAP_MAX - len(outline.render(notes(1)))
    assert len(outline.render(notes(size))) == outline.MAP_MAX
    assert "shortened" not in outline.render(notes(size))
    assert "(Long notes are shortened.)" in outline.render(notes(size + 1))


def test_the_map_follows_the_conversation_as_it_changes(conn):
    conv = db.create_conversation(conn, "local", "m")["id"]
    q1, a1 = turn(conn, conv, None, "first try", "reply ALPHA")
    note = anchor(conn, conv, a1, "ALPHA", kind="note")["anchor"]["id"]

    def the_map():
        return outline.for_turn(conn, conv, None)
    assert "Nothing written in it yet" in the_map()
    db.update_note(conn, note, "now it has text")
    assert "The note says: now it has text" in the_map() and "replaced" not in the_map()
    db.start_edit(conn, q1, "second try", "local", "m")
    assert 'Note "ALPHA" (on a message the user has since replaced)' in the_map()
    db.delete_anchor(conn, note)
    assert the_map() == ""


def test_a_long_map_is_shortened_and_says_so(conn):
    conv = db.create_conversation(conn, "local", "m")["id"]
    _, a1 = turn(conn, conv, None, "q", "word " * 600)
    for _ in range(12):
        db.create_anchor(conn, conv, message_id=a1, kind="note", start=0, end=4, quote="word", body="x" * 5000)
    text = outline.for_turn(conn, conv, None)
    assert "(Long notes are shortened.)" in text and 'Note "word (12)"' in text
    for _ in range(80):
        db.create_anchor(conn, conv, message_id=a1, kind="note", start=0, end=4, quote="word", body="x" * 5000)
    text = outline.for_turn(conn, conv, None)
    assert "names only.)" in text and 'Note "word (92)"' in text and "xxx" not in text
    for _ in range(700):
        db.create_anchor(conn, conv, message_id=a1, kind="bookmark", start=0, end=4, quote="word", body=None)
    text = outline.for_turn(conn, conv, None)
    shown = text.count("\n- ")
    assert f"(Names only, and {792 - shown} more aren't shown.)" in text and len(text) < outline.MAP_MAX + 300


def test_names_are_unique_in_a_conversation_and_never_change(conn):
    conv = db.create_conversation(conn, "local", "m")["id"]
    _, a1 = turn(conn, conv, None, "q", "Alpha alpha *** Main thread, and a much longer sentence that goes on and on")
    made = [anchor(conn, conv, a1, q, kind=k)["anchor"] for q, k in (
        ("Alpha", "note"), ("alpha", "thread"), ("***", "bookmark"), ("Main thread", "note"),
        ("a much longer sentence that goes on and on", "note"),
        ("Main thread, and a much longer sentence that goes on and on", "note"))]
    assert [a["name"] for a in made] == [
        "Alpha", "alpha (2)", "Bookmark", "Main thread (2)", "a much longer sentence that goes on and on",
        "Main thread, and a much longer sentence that…"]
    db.delete_anchor(conn, made[0]["id"])
    assert {a["name"] for a in db.conversation_full(conn, conv)["anchors"]} == {a["name"] for a in made[1:]}
    other = db.create_conversation(conn, "local", "m")["id"]
    _, b1 = turn(conn, other, None, "q", "alpha")
    assert anchor(conn, other, b1, "alpha")["anchor"]["name"] == "alpha"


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
    assert "second try" in main_seen
    assert main_seen.count("first try") == 2   # where the thread and the note came from, in the map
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
