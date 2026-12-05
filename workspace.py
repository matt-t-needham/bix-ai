"""bix-ai's only write paths: todo suggestions dropped in the jobs inbox, and
free-form drafts in bix-infra/outbox/. Stdlib-only — shared by tools.py (the
app) and bix_mcp.py (pro mode's MCP server), like fs_core.

Todos live in the jobs database, which this container never touches. ai.Bix
only suggests: each add or complete is one JSON file in the inbox directory
(TODOS_INBOX), which jobs validates and ingests. A new todo becomes state 0
(not ready) for Matt to mark ready; a complete becomes an "ai.Bix thinks this
is done" item for Matt to confirm, never a state change. Todos are read from
the export jobs writes after every change (TODOS_EXPORT). The file shapes are
the jobs <-> ai.Bix contract (v1); jobs rejects anything else.

Everything written is tagged with who wrote it (`actor`, e.g.
"local:gemma4:26b"), because an entry a model wrote must stay recognisable as
one. Paths are read from the environment at call time so tests can point them
elsewhere.

Every function returns a one-line result for the model, or raises
WorkspaceError with a message to hand back to it.
"""
import fcntl
import json
import os
import re
import secrets
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

PROJECT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
OUTBOX_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}\.(md|txt)$")
STATES = {0: "not ready", 1: "ready to start", 2: "in progress", 3: "done", 4: "dismissed"}
# States complete_todo may suggest done. In progress (2) belongs to the agent working it.
SUGGESTABLE = (0, 1)
MAX_TASK = 200
MAX_FIELD = 1000
MAX_NOTES = 10_000                 # jobs' notes limit
MAX_STEPS = 30
MAX_INBOX_BYTES = 64 * 1024        # jobs rejects bigger inbox files
MAX_OUTBOX_BYTES = 100_000


class WorkspaceError(ValueError):
    pass


class TodosUnavailable(WorkspaceError):
    """The inbox or export isn't there or can't be read: a deployment fault,
    not the model's mistake. Messages never carry todo text, so callers may log them."""


def todos_inbox() -> Path:
    return Path(os.environ.get("TODOS_INBOX", "/todos-inbox"))


def todos_export() -> Path:
    return Path(os.environ.get("TODOS_EXPORT", "/todos-export/todos.json"))


def outbox_dir() -> Path:
    return Path(os.environ.get("OUTBOX_DIR", "/home/matt/apps/bix-infra/outbox"))


# ── File plumbing ─────────────────────────────────────────────────────────────

@contextmanager
def _locked(directory: Path):
    if not directory.is_dir():
        raise WorkspaceError(f"{directory} does not exist or is not writable from here")
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)                      # releases the lock


def _target(directory: Path, filename: str) -> Path:
    path = directory / filename
    if path.is_symlink():
        raise WorkspaceError(f"{filename} is a symlink — refusing to write through it")
    if path.resolve().parent != directory.resolve():
        raise WorkspaceError(f"{filename} is outside {directory}")
    return path


def _atomic_write(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(tmp, 0o664)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _one_line(value, field: str, limit: int, required: bool = False) -> str:
    text = " ".join(str(value or "").split())           # collapse newlines/whitespace
    if required and not text:
        raise WorkspaceError(f"{field} is required")
    if len(text) > limit:
        raise WorkspaceError(f"{field} is {len(text)} chars; the limit is {limit}")
    return text


def _actor(actor: str) -> str:
    return _one_line(actor, "actor", 100) or "unknown model"


# ── Todos: inbox (suggestions out) and export (todos in) ─────────────────────

def _project(project: str) -> str:
    project = (project or "").strip().lower()
    if project.endswith(".md"):
        project = project[:-3]
    if not PROJECT_RE.match(project):
        raise WorkspaceError(
            f"'{project}' is not a valid project name — lowercase letters, digits, _ and -, "
            "e.g. 'bix-ai' or 'rageagain_channel'")
    return project


def _write_inbox(payload: dict) -> str:
    """One suggestion as `<unix_ms>-<8 hex>.json`, written to a dotfile and
    renamed so jobs (which skips dotfiles) never reads a partial one."""
    directory = todos_inbox()
    if not directory.is_dir():
        raise TodosUnavailable(f"the todo inbox {directory} isn't mounted here")
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(data) > MAX_INBOX_BYTES:
        raise WorkspaceError(f"the suggestion is {len(data):,} bytes; the limit is {MAX_INBOX_BYTES:,}")
    name = f"{time.time_ns() // 1_000_000}-{secrets.token_hex(4)}.json"
    tmp = directory / f".{name}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, directory / name)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return name


def _load_export() -> tuple[str, list[dict]]:
    """(generated_at, todos) from the jobs export. Missing or malformed is an
    error, never an empty list: "no todos" must mean there are none."""
    path = todos_export()
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise TodosUnavailable(f"the todo export {path} doesn't exist") from None
    except (OSError, UnicodeDecodeError) as e:
        raise TodosUnavailable(f"the todo export {path} can't be read: {e.__class__.__name__}") from None
    except json.JSONDecodeError as e:
        raise TodosUnavailable(f"the todo export {path} isn't valid JSON ({e.msg}, line {e.lineno})") from None
    if not isinstance(doc, dict) or doc.get("v") != 1 or not isinstance(doc.get("todos"), list):
        raise TodosUnavailable(f"the todo export {path} isn't a v1 export")
    for i, t in enumerate(doc["todos"]):
        if not (isinstance(t, dict) and isinstance(t.get("id"), str) and isinstance(t.get("project"), str)
                and isinstance(t.get("text"), str) and t.get("state") in STATES):
            raise TodosUnavailable(f"the todo export {path} has a malformed item at index {i}")
    return str(doc.get("generated_at") or "unknown"), doc["todos"]


def _short(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def add_todo(project: str, task: str, why: str = "", notes: str = "", actor: str = "") -> str:
    project = _project(project)
    task = _one_line(task, "task", MAX_TASK, required=True)
    payload = {"v": 1, "kind": "add", "project": project, "text": task}
    why = _one_line(why, "why", MAX_FIELD)
    notes = _one_line(notes, "notes", MAX_FIELD)
    if why:
        payload["why"] = why
    if notes:
        payload["notes"] = notes
    payload["actor"] = _actor(actor)
    _write_inbox(payload)
    return (f"Suggested a new {project} todo: {task}. Jobs adds it as not ready; "
            "Matt decides whether it goes ahead.")


def add_plan(project: str, title: str, goal: str, steps: list, effort: str = "",
             actor: str = "") -> str:
    project = _project(project)
    title = _one_line(title, "title", MAX_TASK, required=True)
    goal = _one_line(goal, "goal", MAX_FIELD, required=True)
    effort = _one_line(effort, "effort", 20).lower()
    if effort and effort not in {"small", "medium", "large"}:
        raise WorkspaceError("effort must be small, medium or large")
    if not isinstance(steps, list) or not steps:
        raise WorkspaceError("steps must be a non-empty list of strings")
    if len(steps) > MAX_STEPS:
        raise WorkspaceError(f"{len(steps)} steps; the limit is {MAX_STEPS}")
    steps = [_one_line(s, f"step {i}", MAX_FIELD, required=True) for i, s in enumerate(steps, 1)]
    lines = [f"**Goal:** {goal}"]
    if effort:
        lines.append(f"**Effort:** {effort}")
    lines += ["", *(f"{i}. {s}" for i, s in enumerate(steps, 1))]
    notes = "\n".join(lines)
    if len(notes) > MAX_NOTES:
        raise WorkspaceError(f"the plan is {len(notes):,} chars; the limit is {MAX_NOTES:,} — shorten the steps")
    _write_inbox({"v": 1, "kind": "add", "project": project, "text": title,
                  "notes": notes, "actor": _actor(actor)})
    return (f"Suggested plan '{title}' as a {project} todo ({len(steps)} steps in its notes). "
            "Jobs adds it as not ready; Matt decides whether it goes ahead.")


def complete_todo(project: str, match: str, actor: str = "") -> str:
    project = _project(project)
    needle = _one_line(match, "match", MAX_TASK, required=True)
    _, todos = _load_export()
    mine = [t for t in todos if t["project"] == project]
    by_id = [t for t in mine if t["id"] == needle]
    hits = by_id or [t for t in mine if t["state"] in (0, 1, 2) and needle.lower() in t["text"].lower()]
    if not hits:
        raise WorkspaceError(f"No open {project} todo has the id or text '{needle}' — check list_todos")
    if len(hits) > 1:
        found = "; ".join(f"{t['id']}: {_short(t['text'], 80)}" for t in hits[:5])
        raise WorkspaceError(
            f"'{needle}' matches {len(hits)} open items — pass one id instead: {found}")
    item = hits[0]
    if item["state"] not in SUGGESTABLE:
        why = (" — it belongs to the agent working it and closes when its PR merges"
               if item["state"] == 2 else "")
        raise WorkspaceError(f"'{_short(item['text'], 80)}' is {STATES[item['state']]}{why}")
    _write_inbox({"v": 1, "kind": "complete", "id": item["id"], "seen_state": item["state"],
                  "actor": _actor(actor)})
    return (f"Suggested to Matt that this {project} todo is done: {_short(item['text'], 120)}. "
            "It stays open until Matt confirms it in jobs.")


def list_todos(project: str, include_done=False) -> str:
    project = _project(project)
    include_done = include_done is True or str(include_done).lower() == "true"
    generated_at, todos = _load_export()
    mine = [t for t in todos if t["project"] == project]
    shown = mine if include_done else [t for t in mine if t["state"] in (0, 1, 2)]
    if not shown:
        projects = ", ".join(sorted({t["project"] for t in todos})) or "none"
        kind = "todos" if include_done or not mine else "open todos"
        return f"No {kind} for '{project}' (export of {generated_at}). Projects with todos: {projects}."
    lines = [f"{project}: {len(shown)} {'todos' if include_done else 'open todos'} "
             f"(export of {generated_at})"]
    for t in shown:
        lines.append(f"- [{t['id']}] {STATES[t['state']]}: {_short(t['text'], 300)}")
        for label in ("why", "notes"):
            if isinstance(t.get(label), str) and t[label].strip():
                lines.append(f"  {label.capitalize()}: {_short(t[label], 300)}")
    return "\n".join(lines)


# ── Outbox ────────────────────────────────────────────────────────────────────

def write_outbox(name: str, content: str, actor: str = "") -> str:
    name = (name or "").strip()
    if not OUTBOX_NAME_RE.match(name):
        raise WorkspaceError(
            "name must be a plain file name ending in .md or .txt (letters, digits, . _ -), e.g. 'blog-draft.md'")
    content = str(content or "")
    if not content.strip():
        raise WorkspaceError("content is empty")
    if len(content.encode("utf-8")) > MAX_OUTBOX_BYTES:
        raise WorkspaceError(f"content is over {MAX_OUTBOX_BYTES // 1000} KB")
    stamp = f"written by ai.Bix ({_actor(actor)}) at {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC"
    header = f"<!-- {stamp} -->" if name.endswith(".md") else f"[{stamp}]"
    directory = outbox_dir()
    path = _target(directory, name)
    with _locked(directory):
        existed = path.exists()
        _atomic_write(path, f"{header}\n{content.rstrip()}\n")
    return f"{'Overwrote' if existed else 'Wrote'} {path} ({len(content):,} chars)"
