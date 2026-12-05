"""workspace.py — bix-ai's only write path (todo suggestions and outbox/)."""
import json
import os
import re

import pytest

import workspace
from workspace import TodosUnavailable, WorkspaceError

INBOX_NAME = re.compile(r"^\d{13}-[0-9a-f]{8}\.json$")


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    inbox, outbox = tmp_path / "inbox", tmp_path / "outbox"
    inbox.mkdir()
    outbox.mkdir()
    monkeypatch.setenv("TODOS_INBOX", str(inbox))
    monkeypatch.setenv("TODOS_EXPORT", str(tmp_path / "export" / "todos.json"))
    monkeypatch.setenv("OUTBOX_DIR", str(outbox))
    return inbox, outbox


def _lines(path):
    return path.read_text().splitlines()


def _export(todos):
    path = workspace.todos_export()
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"v": 1, "generated_at": "2026-12-04T10:00:00Z", "todos": [
        {"id": f"id{i:08d}", "project": "bix-ai", "why": "", "notes": "", **t}
        for i, t in enumerate(todos)]}))


def _inbox(inbox):
    return [json.loads((inbox / n).read_text()) for n in sorted(os.listdir(inbox))]


# ── Todo suggestions ──────────────────────────────────────────────────────────

def test_add_writes_exactly_the_contract_shape_atomically(dirs, monkeypatch):
    """Jobs rejects unknown keys and reads any non-dot file it sees, so the
    payload must be exact and only ever appear whole, under its final name."""
    inbox, _ = dirs
    seen_before_rename = []
    real_replace = os.replace

    def spying_replace(src, dst):
        seen_before_rename.append(sorted(os.listdir(inbox)))
        real_replace(src, dst)
    monkeypatch.setattr(workspace.os, "replace", spying_replace)

    workspace.add_todo("Bix-AI.md", "Write\n tools", why="asked for", actor="local:gemma4:26b")

    assert len(seen_before_rename) == 1
    assert all(n.startswith(".") for n in seen_before_rename[0])     # only the dot temp file
    names = os.listdir(inbox)
    assert len(names) == 1 and INBOX_NAME.match(names[0])
    assert _inbox(inbox) == [{"v": 1, "kind": "add", "project": "bix-ai", "text": "Write tools",
                              "why": "asked for", "actor": "local:gemma4:26b"}]


def test_complete_refuses_in_progress_and_ambiguous_and_sends_the_seen_state(dirs):
    inbox, _ = dirs
    _export([{"text": "Plan mode — present a plan first", "state": 2},
             {"text": "Chat history — persist conversations", "state": 1},
             {"text": "Chat export", "state": 0},
             {"text": "Chat polish", "state": 3}])
    with pytest.raises(WorkspaceError, match="in progress"):
        workspace.complete_todo("bix-ai", "plan mode", actor="x")
    with pytest.raises(WorkspaceError, match="matches 2 open items"):
        workspace.complete_todo("bix-ai", "chat", actor="x")             # the done one doesn't count
    assert os.listdir(inbox) == []

    out = workspace.complete_todo("bix-ai", "id00000001", actor="x")      # by id
    assert "Matt" in out and "stays open" in out
    assert _inbox(inbox) == [{"v": 1, "kind": "complete", "id": "id00000001",
                              "seen_state": 1, "actor": "x"}]


def test_list_todos_without_an_export_is_an_error_not_an_empty_list(dirs):
    with pytest.raises(TodosUnavailable, match="doesn't exist"):
        workspace.list_todos("bix-ai")


# ── outbox ────────────────────────────────────────────────────────────────────

def test_write_outbox_md_and_txt_with_provenance(dirs):
    _, outbox = dirs
    assert workspace.write_outbox("draft.md", "# Hi\n\nBody", actor="api:claude").startswith("Wrote")
    lines = _lines(outbox / "draft.md")
    assert lines[0].startswith("<!-- written by ai.Bix (api:claude) at ") and lines[0].endswith(" UTC -->")
    assert lines[1:] == ["# Hi", "", "Body"]
    workspace.write_outbox("notes.txt", "plain", actor="x")
    assert _lines(outbox / "notes.txt")[0].startswith("[written by ai.Bix (x) at ")
    assert workspace.write_outbox("draft.md", "v2", actor="x").startswith("Overwrote")
    assert _lines(outbox / "draft.md")[1:] == ["v2"]


@pytest.mark.parametrize("name", ["../x.md", "a/b.md", "x.sh", "x.md.sh", ".hidden.md", "", "x" * 90 + ".md"])
def test_write_outbox_rejects_bad_names(dirs, name):
    with pytest.raises(WorkspaceError):
        workspace.write_outbox(name, "c", actor="x")


def test_write_outbox_limits(dirs):
    with pytest.raises(WorkspaceError, match="empty"):
        workspace.write_outbox("a.md", "  \n", actor="x")
    with pytest.raises(WorkspaceError, match="KB"):
        workspace.write_outbox("a.md", "x" * 100_001, actor="x")


def test_outbox_writes_leave_no_temp_files(dirs):
    _, outbox = dirs
    workspace.write_outbox("a.md", "c", actor="x")
    assert sorted(os.listdir(outbox)) == ["a.md"]
