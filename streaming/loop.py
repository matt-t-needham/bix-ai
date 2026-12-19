"""The tool loop, over any provider.

Streams a provider turn; when it ends asking for tools, runs them, appends
the assistant turn and the results, and streams the next turn. Yields the
providers' events (TurnEnd only once, at the very end), a ToolCall and
ToolResult per tool run, and one Usage summed over all turns before the
final TurnEnd. A later turn's text starts a new paragraph. A failure is a
ProviderError and ends the stream. Pro runs its own loop inside the CLI and
always ends with stop="end", so it passes through.
"""
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable

from streaming.events import (
    Event, Provider, ProviderError, TextDelta, ToolCall, ToolResult, ToolSpec, TurnEnd, Usage,
)

log = logging.getLogger("router")

# (name, input) -> (result text, is_error)
Executor = Callable[[str, dict], Awaitable[tuple[str, bool]]]


async def run_tool_loop(provider: Provider, messages: list[dict], *, model: str, system: str,
                        tools: list[ToolSpec], max_tokens: int, execute: Executor,
                        max_turns: int, max_seconds: float,
                        clock: Callable[[], float] = time.monotonic) -> AsyncIterator[Event]:
    start = clock()
    current = list(messages)
    tokens_in = tokens_out = 0
    estimated = wrote = False
    for turn in range(max_turns):
        if clock() - start > max_seconds:
            yield ProviderError(f"Stopped: the reply ran past the {round(max_seconds)} s limit.")
            return
        end: TurnEnd | None = None
        gap = wrote   # this turn's text starts a new paragraph
        try:
            async for ev in provider.stream(current, model=model, system=system,
                                            tools=tools, max_tokens=max_tokens):
                if isinstance(ev, Usage):
                    tokens_in += ev.input_tokens
                    tokens_out += ev.output_tokens
                    estimated = estimated or ev.estimated
                elif isinstance(ev, TurnEnd):
                    end = ev
                else:
                    if isinstance(ev, TextDelta) and ev.text:
                        if gap:
                            yield TextDelta("\n\n")
                        wrote, gap = True, False
                    yield ev
                    if isinstance(ev, ProviderError):
                        return
        except Exception as e:
            log.exception("provider %s failed model=%s", provider.name, model)
            yield ProviderError(f"{provider.name}: {e.__class__.__name__}: {e}")
            return
        if end is None:
            yield ProviderError(f"{provider.name}: the turn ended without finishing")
            return
        if end.stop == "max_tokens" and end.tool_calls:
            yield ProviderError("The reply hit the output-token limit in the middle of a tool call.")
            return
        if end.stop != "tool_use":
            yield Usage(tokens_in, tokens_out, estimated)
            yield end
            return
        current.append(end.assistant)
        results = []
        for call in end.tool_calls:
            yield ToolCall(call.id, call.name, call.input)
            text, is_error = await execute(call.name, call.input)
            log.info("tool ran name=%s is_error=%s turn=%d", call.name, is_error, turn)
            yield ToolResult(call.id, text, is_error)
            block: dict = {"type": "tool_result", "tool_use_id": call.id, "content": text}
            if is_error:
                block["is_error"] = True
            results.append(block)
        current.append({"role": "user", "content": results})
    yield ProviderError(f"Stopped: more than {max_turns} tool turns.")
