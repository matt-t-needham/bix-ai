"""The typed events every provider yields, and the provider interface.

A provider streams one model turn:

    stream(messages, *, model, system, tools, max_tokens) -> AsyncIterator[Event]

`messages` are canonical (Anthropic-shaped: role + str or content blocks).
`tools` are ToolSpecs; each provider converts them to its own wire shape.
A turn ends with exactly one TurnEnd, or with a ProviderError instead.
Usage comes once per turn, before TurnEnd. streaming/loop.py runs the tool
loop over any provider and yields the same events to the caller.

Only Pro yields the Agent* events. `agent` is the CLI's own id for an agent;
agent_threads.py turns it into a thread.
"""
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Literal, Protocol


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ThinkingDelta:
    text: str


@dataclass(frozen=True)
class Status:
    """Proof of life while output accumulates invisibly (slow local model)."""
    message: str


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass(frozen=True)
class ToolResult:
    id: str
    content: str
    is_error: bool


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int
    estimated: bool


@dataclass(frozen=True)
class ProviderError:
    message: str
    quota: bool = False   # Pro: the subscription's usage limit


@dataclass(frozen=True)
class TimeLimitReached(ProviderError):
    """We stopped a Pro reply ourselves: nothing broke, so its agents end as stopped."""


@dataclass(frozen=True)
class TurnEnd:
    stop: Literal["end", "tool_use", "max_tokens"]
    tool_calls: tuple[ToolCall, ...] = ()
    # The turn as a canonical assistant message, for the tool loop to append.
    assistant: dict = field(default_factory=dict)


@dataclass(frozen=True)
class AgentStarted:
    """Comes right after the text event that puts `title_line` in the parent's text."""
    agent: str
    parent: str | None   # the agent that started it; None for the reply itself
    title: str           # plain text
    title_line: str      # the same, as Markdown source
    brief: str


@dataclass(frozen=True)
class AgentEvent:
    agent: str
    event: TextDelta | ThinkingDelta | Status


@dataclass(frozen=True)
class AgentUsage:
    """What the agent has used so far (running totals), and the model it runs on."""
    agent: str
    model: str
    usage: Usage


AgentEnd = Literal["done", "failed", "stopped"]


@dataclass(frozen=True)
class AgentFinished:
    agent: str
    state: AgentEnd
    answer: str   # for "done"
    error: str    # for the others


AnyAgentEvent = AgentStarted | AgentEvent | AgentUsage | AgentFinished
Event = (TextDelta | ThinkingDelta | Status | ToolCall | ToolResult | Usage | ProviderError | TurnEnd
         | AnyAgentEvent)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict


class Provider(Protocol):
    name: str

    def stream(self, messages: list[dict], *, model: str, system: str,
               tools: list[ToolSpec], max_tokens: int) -> AsyncIterator[Event]: ...
