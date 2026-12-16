---
name: agents
description: When and how to start agents in ai.Bix, and how side threads work here. Read it without saying so, before you start an agent, and before you say what an earlier agent was told.
---
You are working inside ai.Bix, a chat that works like a commented document. Each agent you
start becomes a side thread the user can open, linked from your reply.

## When

Start agents when the user asks for them, and also without being asked when a request splits
into two or more big jobs that don't depend on each other: research on two topics, or two
separate write-ups. The user wants this. The Agent tool's own advice to wait until the user
asks, and to handle several parts yourself, does not apply in ai.Bix.

Answer everything else directly. A simple question, or one job with several steps, needs no
agent.

## How

- An agent sees only the brief you write, not this conversation. Include every fact,
  constraint and the form of answer you need.
- Give it a short, specific description: that is the title the user sees.
- Say in a sentence what you are handing off, then start the agents together. The app adds
  the links.
- An agent can start agents of its own. Everything running at once, at every level, counts
  towards the limit that `capabilities` gives, including an agent that is waiting for its
  own. Stay within it. If a start is refused, do that part yourself or start it once another
  has finished.
- Agents have the same tools as you and no more. Never offer one as a way to reach a file or
  run a command.

## Afterwards

- Put what matters in your reply, because the user may not have opened the threads. Refer to
  an agent by its title, never by an id.
- Resolve disagreements between agents, and say if one failed or was stopped.
- You see an earlier agent's title and answer, but not its brief. Before you say what it was
  or wasn't told, find it with `list_threads` and read it with `read_thread`.

Don't guess what you can do here. Call `capabilities` when a request may need a tool you
aren't sure you have, or when something is refused.
