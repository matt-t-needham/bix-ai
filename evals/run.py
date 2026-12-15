#!/usr/bin/env python3
"""Run the agents evals against the real `claude` CLI and local Ollama. See README.md.

    python3 evals/run.py --label baseline
    python3 evals/run.py --label try --case brief --runs 1
    python3 evals/run.py --label baseline --regrade    # grade the saved transcripts again
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import context  # noqa: E402  (the app's own system prompt and prompt builder)
from cases import CASES  # noqa: E402
from streaming.pro import build_prompt, is_quota  # noqa: E402

CLAUDE = os.environ.get("CLAUDE_BIN", "/home/matt/.local/bin/claude")
# On this host Ollama listens on the Docker bridge, not on localhost.
OLLAMA = os.environ.get("OLLAMA_HOST", "http://172.17.0.1:11434")
LOCAL_MODEL = "qwen4:35b-a3b"
JUDGE_MODEL = "claude-sonnet-5-5"
TOOLS = "Agent,Skill,WebSearch,WebFetch"
FORBIDDEN = {"Bash", "Read", "Write", "Edit", "NotebookEdit", "Glob", "Grep"}
MAX_CLI = 3
TIMEOUT_S = 300
LOCAL_TIMEOUT_S = 600

# An empty directory outside any repo, so the CLI finds no CLAUDE.md or project there. It's
# fixed because the CLI keeps a folder in ~/.claude/projects for each directory it runs in.
CWD = Path.home() / ".cache/bix-ai-evals/cwd"

quota_hit = Event()   # once the subscription's limit is reached, start nothing more


class RunError(Exception):
    """The run says nothing about the model: crash, timeout, logged out, usage limit."""


@dataclass
class Run:
    model: str                                        # as the run itself reported it
    text: str = ""                                    # everything the main reply says
    agents: list = field(default_factory=list)        # inputs of the real agents that ran
    web_fetches: int = 0                              # page lookups (built-in web-fetch agent)
    nested: int = 0                                   # agents started by agents
    tools_offered: list = field(default_factory=list)
    tools_used: list = field(default_factory=list)


def cli_env() -> dict:
    """No API key, so the subscription pays, and nothing from a Claude Code session this
    script may itself be running in."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("CLAUDE", "ANTHROPIC")) and k != "OPENROUTER_API_KEY"}
    return env | {"CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
                  "CLAUDE_CODE_DISABLE_BUNDLED_SKILLS": "1",
                  "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}


def call_claude(prompt: str, out: Path, args: list[str]) -> None:
    """Run the CLI once and leave its stream-json in `out`. Raises RunError unless it
    finished cleanly."""
    if quota_hit.is_set():
        raise RunError("not run: the usage limit was reached")
    cmd = [CLAUDE, "-p", "--output-format", "stream-json", "--verbose",
           "--no-session-persistence", "--setting-sources", "", "--strict-mcp-config", *args]
    err_file = out.with_suffix(".stderr")
    with out.open("w") as stdout, err_file.open("w") as stderr:
        try:
            proc = subprocess.run(cmd, input=prompt, text=True, stdout=stdout, stderr=stderr,
                                  cwd=CWD, env=cli_env(), timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise RunError(f"timed out after {TIMEOUT_S} s") from None
    if proc.returncode != 0:
        if any(e["type"] == "result" for e in events(out)):
            check_finished(out)   # the result event says more than the exit code
        raise RunError(f"claude exited {proc.returncode}: {err_file.read_text()[:300]}")


def events(out: Path) -> list[dict]:
    """A run cut off by the timeout can end in half a line; check_finished reports it."""
    found = []
    for line in out.read_text().splitlines():
        try:
            found.append(json.loads(line))
        except json.JSONDecodeError:
            found.append({"type": "unparsed", "line": line[:200]})
    return found


def check_finished(out: Path) -> list[dict]:
    evs = events(out)
    for e in evs:
        if e["type"] == "rate_limit_event" and e["rate_limit_info"].get("status") == "rejected":
            quota_hit.set()
            raise RunError("usage limit reached")
    result = next((e for e in evs if e["type"] == "result"), None)
    if result is None:
        raise RunError("no result: the run was cut off (timeout or crash)")
    if result.get("is_error"):
        message = str(result.get("result") or result.get("errors") or result.get("subtype"))
        if is_quota(message):
            quota_hit.set()
        raise RunError(message[:300])
    return evs


def blocks(event: dict) -> list[dict]:
    content = (event.get("message") or {}).get("content")
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def parse_run(out: Path) -> Run:
    evs = check_finished(out)
    init = next(e for e in evs if e["type"] == "system" and e.get("subtype") == "init")
    run = Run(model=init["model"])
    run.tools_offered = init["tools"]
    if bad := FORBIDDEN & set(run.tools_offered):
        raise RunError(f"the run was offered {sorted(bad)}")
    # An agent really ran if messages came back labelled with its tool_use id.
    ran = {e["parent_tool_use_id"] for e in evs if e.get("parent_tool_use_id")}
    text = []
    for e in evs:
        if e["type"] != "assistant":
            continue
        for b in blocks(e):
            main = not e.get("parent_tool_use_id")
            if b["type"] == "text" and main:
                text.append(b["text"])
            elif b["type"] == "tool_use":
                run.tools_used.append(b["name"])
                if b["name"] != "Agent" or b["id"] not in ran:
                    continue
                if b["input"].get("subagent_type") == "web-fetch":
                    run.web_fetches += 1
                elif main:
                    run.agents.append(b["input"])
                else:
                    run.nested += 1
    run.text = "\n\n".join(text)
    return run


def run_cloud(case: dict, out: Path, opts: argparse.Namespace) -> None:
    args = ["--include-partial-messages", "--forward-subagent-text", "--tools", TOOLS,
            "--allowedTools", TOOLS, "--append-system-prompt", context.SYSTEM,
            "--model", opts.model]
    if opts.plugin_dir:
        args += ["--plugin-dir", str(Path(opts.plugin_dir).resolve())]
    call_claude(build_prompt(case["messages"]), out, args)


def run_local(case: dict, out: Path) -> None:
    """The same endpoint and message shape the app's local mode uses."""
    body = json.dumps({"model": LOCAL_MODEL, "stream": False, "messages": [
        {"role": "system", "content": context.SYSTEM}, *case["messages"]]}).encode()
    req = urllib.request.Request(f"{OLLAMA}/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=LOCAL_TIMEOUT_S) as resp:
        out.write_bytes(resp.read())


def parse_local(out: Path) -> Run:
    reply = json.loads(out.read_text())
    return Run(model=reply["model"], text=reply["choices"][0]["message"]["content"] or "")


def make_judge(out: Path):
    """A judge for one run. Each call's transcript is kept beside the run's."""
    calls = 0

    def judge(rubric: str, answer: dict, material: str) -> dict:
        nonlocal calls
        calls += 1
        judged = out.with_suffix(f".judge{calls}.jsonl")
        schema = {"type": "object", "properties": answer, "required": list(answer)}
        call_claude(material, judged, ["--tools", "", "--system-prompt", rubric,
                                       "--json-schema", json.dumps(schema),
                                       "--model", JUDGE_MODEL])
        result = next(e for e in check_finished(judged) if e["type"] == "result")
        return result["structured_output"]
    return judge


def one(case: dict, n: int, folder: Path, opts: argparse.Namespace) -> dict:
    out = folder / f"{case['name']}.{n}.jsonl"
    local = case.get("local", False)
    row = {"case": case["name"], "run": n}
    out.with_suffix(".error.txt").unlink(missing_ok=True)   # from an earlier grading
    started = time.monotonic()
    try:
        if not opts.regrade:
            run_local(case, out) if local else run_cloud(case, out, opts)
            row["seconds"] = round(time.monotonic() - started)
        run = parse_local(out) if local else parse_run(out)
        row |= {"model": run.model, "agents": len(run.agents), "nested": run.nested,
                "web_fetches": run.web_fetches}
        row |= case["check"](run, make_judge(out))
        status = "pass" if row["pass"] else "FAIL"
    except Exception as e:   # every kind of breakage is an ERROR row, with its traceback saved
        row["error"] = f"{type(e).__name__}: {e}"
        out.with_suffix(".error.txt").write_text(traceback.format_exc())
        status = "ERROR"
    print(f"{status:5} {case['name']} #{n} ({row.get('seconds', '-')} s) "
          f"{row.get('outcome', '')} {row.get('error') or row['note']}", flush=True)
    return row


def table(rows: list[dict]) -> str:
    lines = ["| Case | Passed | Errors | Agents per run | Outcomes |", "|---|---|---|---|---|"]
    for name in dict.fromkeys(r["case"] for r in rows):
        mine = [r for r in rows if r["case"] == name]
        graded = [r for r in mine if "error" not in r]
        seen = [r["outcome"] for r in graded if "outcome" in r]
        outcomes = ", ".join(f"{o}: {seen.count(o)}" for o in dict.fromkeys(seen))
        lines.append(f"| {name} | {sum(r['pass'] for r in graded)}/{len(graded)} "
                     f"| {len(mine) - len(graded)} "
                     f"| {' '.join(str(r['agents']) for r in graded)} | {outcomes} |")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True, help="names the folder under evals/transcripts/")
    p.add_argument("--case", help="a case, or a group such as 'asked'")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--model", default="claude-sonnet-5-5")
    p.add_argument("--plugin-dir")
    p.add_argument("--regrade", action="store_true", help="grade saved transcripts, run nothing")
    opts = p.parse_args()

    cases = [c for c in CASES if not opts.case or c["name"] == opts.case
             or c["name"].rpartition("-")[0] == opts.case]
    if not cases:
        p.error(f"no case called {opts.case}; there are: {', '.join(c['name'] for c in CASES)}")
    CWD.mkdir(parents=True, exist_ok=True)
    if any(CWD.iterdir()):
        sys.exit(f"{CWD} must be empty")
    folder = HERE / "transcripts" / opts.label
    if not opts.regrade and folder.exists():
        sys.exit(f"{folder} exists: use another label, or remove it")
    folder.mkdir(parents=True, exist_ok=opts.regrade)

    # Ollama has one GPU, so local runs queue on their own; the CLI ones run three at a time.
    with ThreadPoolExecutor(MAX_CLI) as cloud, ThreadPoolExecutor(1) as local:
        futures = [(local if c.get("local") else cloud).submit(one, c, n, folder, opts)
                   for c in cases for n in range(1, opts.runs + 1)]
        rows = [f.result() for f in futures]

    grades = folder / "grades.json"
    if opts.regrade and grades.exists():   # keep the cases this regrade didn't cover
        fresh = {c["name"] for c in cases}
        rows += [r for r in json.loads(grades.read_text()) if r["case"] not in fresh]
        order = [c["name"] for c in CASES]
        rows.sort(key=lambda r: order.index(r["case"]))

    version = subprocess.run([CLAUDE, "--version"], capture_output=True, text=True, check=True)
    models = sorted({r["model"] for r in rows if "model" in r})
    summary = (f"{table(rows)}\n\nCLI {version.stdout.strip()}, models {', '.join(models)}, "
               f"judge {JUDGE_MODEL}\n")
    grades.write_text(json.dumps(rows, indent=1))
    (folder / "summary.md").write_text(summary)
    print(f"\n{summary}")
    return 1 if any("error" in r for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
