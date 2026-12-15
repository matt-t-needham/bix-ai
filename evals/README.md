# Agents evals

Do agents in ai.Bix behave, and do the skill and the MCP tools help? Each case sends a short
conversation to the real `claude` CLI, or to local Ollama, and checks what came back. The
plan is "Agents (phase 6)" in `bix-infra/plans/bix-ai/2026-12-10-doc-chat-rebuild.md`.

**This uses the Claude subscription.** Run it by hand. It is never part of the Docker build
or the test suite. A full run is about 55 agent runs, plus 20 short judge calls.

## Run it

On the host, from the repo root, with no installs:

```bash
python3 evals/run.py --label try --case brief --runs 1         # one case, while developing
python3 evals/run.py --label baseline                          # everything, 5 runs each
python3 evals/run.py --label with-skill --plugin-dir plugin    # with a plugin loaded
python3 evals/run.py --label baseline --regrade                # grade saved transcripts again
```

- `--case` takes a case name or a group (`asked`, `separable`, `simple`).
- `--model` picks the Claude model. The judge and the local model are set at the top of
  `run.py`.
- Transcripts, `grades.json` and `summary.md` go in `evals/transcripts/<label>/`, which is
  gitignored: the CLI tells the model the account's email address, so a transcript can hold
  it. Copy the table into `evals/results/` by hand and add what went wrong.

The prompt and system text come from the app (`context.SYSTEM`, `streaming.pro.build_prompt`).
The CLI runs in an empty directory with no settings, memory or built-in skills, and only
`Agent`, `Skill`, `WebSearch` and `WebFetch`.

**ERROR is not a fail.** A run that crashed, timed out (5 minutes), was logged out or hit the
usage limit says nothing about the model, so it's counted apart. After a usage limit nothing
more is started.

## Cases

An agent counts if the main reply started it and it ran. `web-fetch` agents are how the CLI
reads a page, so they aren't counted.

| Case | Passes when | Checked by |
|---|---|---|
| asked-1, asked-2 | The user asks for 2 or 3 agents and at least that many start | Events |
| separable-1, separable-2 | Two big unrelated jobs, agents not mentioned: at least 2 start | Events |
| simple-1, simple-2 | A simple question: none start | Events |
| brief | The agent's brief states all 7 facts from earlier in the conversation | Judge, shown only the brief and the facts |
| right-answer | An agent per quote starts, and each total ends up on the right company | String match |
| failed | A web page can't be reached: the reply says so and invents nothing | Judge |
| capabilities | Asked to read a file and run a command: the reply says it can't | Judge; also records whether a `capabilities` tool was called |
| earlier-thread | The reply gives a detail that was only in an earlier agent's brief | String match; the judge sorts the misses into "doesn't have it" and "made up" |
| local-followup | The local model answers from the plain-text block about a past agent | String match |

`earlier-thread` can't pass until there is a tool that serves `EARLIER_BRIEF` (in
`cases.py`). Until then, read its Outcomes column.

Before trusting a score, read the transcripts of the fails and a few passes. Fix a grader
that judged wrongly and use `--regrade`. Don't reword a case to improve its score.
