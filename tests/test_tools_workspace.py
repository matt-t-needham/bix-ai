"""The workspace tools as the model sees them (tools.py wiring)."""
import asyncio
import json
import os

import pytest

import tools


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    inbox, outbox = tmp_path / "inbox", tmp_path / "outbox"
    inbox.mkdir()
    outbox.mkdir()
    monkeypatch.setenv("TODOS_INBOX", str(inbox))
    monkeypatch.setenv("TODOS_EXPORT", str(tmp_path / "missing" / "todos.json"))
    monkeypatch.setenv("OUTBOX_DIR", str(outbox))
    return inbox, outbox


def _inbox(inbox):
    return [json.loads((inbox / n).read_text()) for n in sorted(os.listdir(inbox))]


def run(name, tool_input, actor="local:gemma4:26b"):
    return asyncio.run(tools._execute_tool(name, tools.with_actor(name, tool_input, actor)))


def test_write_tools_are_offered_to_every_provider():
    for wire in (tools.FS_TOOLS, [t["function"] for t in tools.OLLAMA_TOOLS]):
        assert tools.WRITE_TOOLS <= {t["name"] for t in wire}


def test_with_actor_only_touches_write_tools_and_overrides_the_model():
    assert tools.with_actor("read_file", {"path": "/x"}, "a") == {"path": "/x"}
    assert tools.with_actor("add_todo", {"task": "t", "_actor": "forged"}, "real")["_actor"] == "real"


def test_add_todo_tags_the_actor_the_adapter_injected(dirs):
    inbox, _ = dirs
    out = run("add_todo", {"project": "infra", "task": "T", "_actor": "forged"})
    assert out.startswith("Suggested a new infra todo")
    assert [m["actor"] for m in _inbox(inbox)] == ["local:gemma4:26b"]


def test_a_missing_export_reaches_the_model_and_the_log(dirs, caplog):
    out = run("list_todos", {"project": "infra"})
    assert out.startswith("Error: can't read the todo list")
    assert "todos unavailable fn=list_todos" in caplog.text


def test_refusals_come_back_as_not_written(dirs):
    out = run("write_outbox", {"name": "x.sh", "content": "rm -rf /"})
    assert out.startswith("Not written:")
    assert not any(dirs[1].iterdir())


def test_os_errors_are_reported_not_swallowed(dirs, monkeypatch, caplog):
    def boom(*a, **k):
        raise PermissionError("read-only file system")
    monkeypatch.setattr(tools.workspace, "write_outbox", boom)
    out = run("write_outbox", {"name": "a.md", "content": "c"})
    assert out == "Not written — the write failed: read-only file system"
    assert "workspace write failed" in caplog.text


def test_every_write_tool_runs_end_to_end(dirs):
    inbox, outbox = dirs
    assert run("add_todo", {"project": "beatshare", "task": "Swing"}).startswith("Suggested")
    assert run("add_plan", {"project": "beatshare", "title": "P", "goal": "G",
                            "steps": ["a", "b"], "effort": "small"}).startswith("Suggested plan")
    workspace_export = os.environ["TODOS_EXPORT"]
    os.makedirs(os.path.dirname(workspace_export))
    with open(workspace_export, "w") as f:
        json.dump({"v": 1, "generated_at": "now", "todos": [
            {"id": "abc", "project": "beatshare", "state": 0, "text": "Swing"}]}, f)
    assert run("complete_todo", {"project": "beatshare", "match": "swing"}).startswith("Suggested to Matt")
    assert run("write_outbox", {"name": "d.md", "content": "hi"}).startswith("Wrote")
    assert (outbox / "d.md").exists()
    plan = _inbox(inbox)[1]
    assert plan["text"] == "P" and plan["notes"] == "**Goal:** G\n**Effort:** small\n\n1. a\n2. b"
    assert [m["kind"] for m in _inbox(inbox)] == ["add", "add", "complete"]


def test_pro_mode_passes_its_model_to_the_mcp_server():
    import json
    from streaming import pro
    cfg = json.loads(pro._mcp_config("claude-opus-5-5"))
    server = cfg["mcpServers"]["bix"]
    assert server["env"]["BIX_ACTOR"] == "pro:claude-opus-5-5"
    assert server["args"] == ["/app/bix_mcp.py"]            # the rest of mcp.json is kept
    assert server["env"]["FS_ROOT"] == "/home/matt/apps"
