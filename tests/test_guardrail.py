"""The local-model guardrail (OpenAIChatProvider): a garbled tool call is
rescued or retried with a nudge, bounded; a clean answer is never retried;
with no tools offered, nothing is classified at all."""
import asyncio

from forge import retry_nudge

from streaming.events import ProviderError, TextDelta, ToolSpec, TurnEnd
from streaming.providers import OpenAIChatProvider
from tests.fakes import FakeClient, collect, openai_lines

TOOLS = [ToolSpec("list_directory", "", {}), ToolSpec("read_file", "", {})]


def tool_turn(name, args, call_id="call_1"):
    return openai_lines([
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": call_id,
                                                "function": {"name": name, "arguments": args}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ])


def run(client, tools=TOOLS, max_retries=2, messages=None):
    provider = OpenAIChatProvider(url="http://ollama.test", client_factory=lambda: client,
                                  max_retries=max_retries, progress_interval=3600)
    events = asyncio.run(collect(provider.stream(
        messages or [{"role": "user", "content": "go"}], model="m", system="SYS",
        tools=tools, max_tokens=100)))
    return provider, events


def test_malformed_tool_json_is_rescued_without_a_retry():
    garbled = 'Sure, calling: {"tool": "list_directory", "args": {"path": "."}} done.'
    client = FakeClient([tool_turn("list_directory", garbled)])
    provider, events = run(client)
    end = events[-1]
    assert len(client.requests) == 1
    assert isinstance(end, TurnEnd) and end.stop == "tool_use"
    assert end.tool_calls[0].input == {"path": "."}
    assert (provider.guardrail_rescues, provider.guardrail_retries) == (1, 0)


def test_unrescuable_garble_is_retried_with_a_nudge_only_in_the_retry():
    client = FakeClient([tool_turn("read_file", "{not json at all"),
                         tool_turn("read_file", '{"path": "a.txt"}', "call_2")])
    messages = [{"role": "user", "content": "read a.txt"}]
    provider, events = run(client, messages=messages)
    assert events[-1].tool_calls[0].input == {"path": "a.txt"}
    assert client.requests[1]["messages"][-1] == {"role": "user", "content": retry_nudge("")}
    assert client.requests[0]["messages"][-1] == {"role": "user", "content": "read a.txt"}
    assert messages == [{"role": "user", "content": "read a.txt"}]
    assert provider.guardrail_retries == 1


def test_exhausted_retries_answer_best_effort_instead_of_failing():
    turn = tool_turn("read_file", "{still not json")
    client = FakeClient([turn, turn])
    _, events = run(client, max_retries=1)
    assert len(client.requests) == 2
    assert not any(isinstance(e, ProviderError) for e in events)
    assert isinstance(events[-1], TurnEnd) and events[-1].stop == "end"


def test_without_tools_a_json_looking_answer_is_just_text():
    prose = 'Example: {"tool": "read_file", "args": {"path": "x.txt"}}'
    client = FakeClient([openai_lines([{"choices": [{"delta": {"content": prose}}]},
                                       {"choices": [{"delta": {}, "finish_reason": "stop"}]}])])
    _, events = run(client, tools=[])
    assert [e.text for e in events if isinstance(e, TextDelta)] == [prose]
    assert events[-1].stop == "end" and events[-1].tool_calls == ()
    assert "tools" not in client.requests[0]
