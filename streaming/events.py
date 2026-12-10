"""The typed events every provider yields, and the provider interface.

A provider streams one model turn:

    stream(messages, *, model, system, tools, max_tokens) -> AsyncIterator[Event]

`messages` are canonical (Anthropic-shaped: role + str or content blocks).
`tools` are ToolSpecs; each provider converts them to its own wire shape.
A turn ends with exactly one TurnEnd, or with a ProviderError instead.
Usage comes once per turn, before TurnEnd. streaming/loop.py runs the tool
loop over any provider and yields the same events to the caller.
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
class TurnEnd:
    stop: Literal["end", "tool_use", "max_tokens"]
    tool_calls: tuple[ToolCall, ...] = ()
    # The turn as a canonical assistant message, for the tool loop to append.
    assistant: dict = field(default_factory=dict)


Event = TextDelta | ThinkingDelta | Status | ToolCall | ToolResult | Usage | ProviderError | TurnEnd


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict


class Provider(Protocol):
    name: str

    def stream(self, messages: list[dict], *, model: str, system: str,
               tools: list[ToolSpec], max_tokens: int) -> AsyncIterator[Event]: ...
