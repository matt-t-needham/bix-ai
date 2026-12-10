"""Provider event goldens: each scenario replays a faked upstream through a
provider and the tool loop, and must yield exactly the recorded events and
send exactly the recorded request bodies. The upstream scripts are ported
from the old app's SSE fixtures. Regenerate only for an intended change:

    RECORD_EVENTS=1 python -m pytest tests/test_provider_goldens.py -q
"""
import asyncio
import dataclasses
import json
import os
from pathlib import Path

import pytest

from streaming.events import ToolSpec
from streaming.loop import run_tool_loop
from streaming.providers import AnthropicProvider, OpenAIChatProvider
from tests.fakes import FakeClient, claude_lines, collect, ollama_text, openai_lines

FIXTURES = Path(__file__).parent / "fixtures" / "events"
RECORD = bool(os.environ.get("RECORD_EVENTS"))

TOOLS = [ToolSpec("read_file", "Read a file.", {"type": "object", "properties": {"path": {"type": "string"}}}),
         ToolSpec("list_directory", "List a directory.", {"type": "object", "properties": {"path": {"type": "string"}}})]


async def fake_execute(name, args):
    return f"RESULT[{name}:{json.dumps(args, sort_keys=True)}]", name == "list_directory"


def claude_text_turn(text="hello there", in_tok=10, out_tok=4):
    return claude_lines([
        ("message_start", {"message": {"usage": {"input_tokens": in_tok}}}),
        ("content_block_start", {"index": 0, "content_block": {"type": "thinking"}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "thinking_delta", "thinking": "Hmm."}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "signature_delta", "signature": "sig"}}),
        ("content_block_stop", {"index": 0}),
        ("content_block_start", {"index": 1, "content_block": {"type": "text"}}),
        ("content_block_delta", {"index": 1, "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop", {"index": 1}),
        ("message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": out_tok}}),
    ])


def claude_mixed_tool_turn():
    return claude_lines([
        ("message_start", {"message": {"usage": {"input_tokens": 12}}}),
        ("content_block_start", {"index": 0, "content_block": {"type": "text"}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "Let me check. "}}),
        ("content_block_stop", {"index": 0}),
        ("content_block_start", {"index": 1, "content_block": {"type": "tool_use", "name": "read_file", "id": "toolu_1"}}),
        ("content_block_delta", {"index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"path": '}}),
        ("content_block_delta", {"index": 1, "delta": {"type": "input_json_delta", "partial_json": '"a.txt"}'}}),
        ("content_block_stop", {"index": 1}),
        ("message_delta", {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}}),
    ])


def claude_tool_turn(tool_id="toolu_1"):
    return claude_lines([
        ("message_start", {"message": {"usage": {"input_tokens": 12}}}),
        ("content_block_start", {"index": 0, "content_block": {"type": "tool_use", "name": "read_file", "id": tool_id}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"path": "a.txt"}'}}),
        ("content_block_stop", {"index": 0}),
        ("message_delta", {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}}),
    ])


def claude_truncated_tool_turn():
    return claude_lines([
        ("message_start", {"message": {"usage": {"input_tokens": 12}}}),
        ("content_block_start", {"index": 0, "content_block": {"type": "text"}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "Writing it. "}}),
        ("content_block_stop", {"index": 0}),
        ("content_block_start", {"index": 1, "content_block": {"type": "tool_use", "name": "read_file", "id": "toolu_1"}}),
        ("content_block_delta", {"index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"path": "/ho'}}),
        ("message_delta", {"delta": {"stop_reason": "max_tokens"}, "usage": {"output_tokens": 4096}}),
    ])


def ollama_two_tool_turn():
    return openai_lines([
        {"choices": [{"delta": {"content": "checking"}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {
            "name": "read_file", "arguments": '{"path": "a.txt"}'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 1, "id": "call_2", "function": {
            "name": "list_directory", "arguments": '{"path": "/tmp"}'}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ])


def openrouter_reasoning_turn():
    return openai_lines([
        {"choices": [{"delta": {"reasoning": "thinking it over"}}]},
        {"choices": [{"delta": {"content": "answer"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 7}},
    ])


def _claude(client):
    return AnthropicProvider("test-key", client_factory=lambda: client, url="https://anthropic.test")


def _openai(client):
    return OpenAIChatProvider(url="http://ollama.test/v1/chat/completions",
                              client_factory=lambda: client, progress_interval=3600)


SCENARIOS = {
    "claude_text": (_claude, FakeClient([claude_text_turn()]), []),
    "claude_mixed_tool_then_text": (
        _claude, FakeClient([claude_mixed_tool_turn(), claude_text_turn("done", 30, 2)]), TOOLS),
    "claude_truncated_tool_call": (_claude, FakeClient([claude_truncated_tool_turn()]), TOOLS),
    "claude_max_turns": (_claude, FakeClient([claude_tool_turn(f"toolu_{i}") for i in range(3)]), TOOLS),
    "claude_upstream_exception": (
        _claude, FakeClient([], raise_on_stream=RuntimeError("connection refused")), []),
    "claude_http_error": (
        _claude, FakeClient([[]], status_code=400,
                            body=b'{"error": {"message": "prompt is too long"}}'), []),
    "ollama_text": (_openai, FakeClient([ollama_text("hi from local")]), []),
    "ollama_two_tools_then_text": (
        _openai, FakeClient([ollama_two_tool_turn(), ollama_text("done")]), TOOLS),
    "ollama_http_error": (
        _openai, FakeClient([[]], status_code=500, body=b'{"error": "model not found"}'), []),
    "openrouter_reasoning_with_usage": (_openai, FakeClient([openrouter_reasoning_turn()]), []),
}


def _as_json(ev):
    return {"type": type(ev).__name__, **json.loads(json.dumps(dataclasses.asdict(ev)))}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_events_match_golden(name):
    make, client, tools = SCENARIOS[name]
    events = asyncio.run(collect(run_tool_loop(
        make(client), [{"role": "user", "content": "hello"}], model="m", system="SYS",
        tools=tools, max_tokens=1000, execute=fake_execute, max_turns=3, max_seconds=60)))
    got = {"events": [_as_json(e) for e in events], "requests": client.requests}
    path = FIXTURES / f"{name}.json"
    if RECORD:
        FIXTURES.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(got, indent=2) + "\n")
        return
    assert path.exists(), f"missing golden {path}: record with RECORD_EVENTS=1"
    assert got == json.loads(path.read_text())
