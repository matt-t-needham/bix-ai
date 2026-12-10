"""Rules in the modules kept from the old app: OpenRouter id checks and caps,
the local-model allowlist's outage fallback, and the slow-model heartbeat."""
import asyncio

import httpx
import pytest

import config
import model_admin
import openrouter
from sse import with_progress
from tests.fakes import collect


@pytest.mark.parametrize("mid,ok", [
    ("qwen/qwen3-coder", True),
    ("meta-llama/llama-4-maverick:free", True),
    ("openrouter/auto", False),            # meta-router: cost estimate meaningless
    ("qwen3-coder", False),
    ("qwen/qwen3 coder", False),
    ("-rf/x", False),
])
def test_openrouter_model_ids(mid, ok):
    assert openrouter.is_valid_model_id(mid) is ok


def test_caps_refuse_at_the_boundary(monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_MAX_USD_PER_REQUEST", 0.50)
    monkeypatch.setattr(config, "OPENROUTER_MAX_USD_PER_DAY", 5.00)
    assert openrouter.check_caps(0.50, 0.0) is None
    assert openrouter.check_caps(0.51, 0.0).startswith("Refused")
    assert openrouter.check_caps(0.10, 4.90) is None
    assert openrouter.check_caps(0.11, 4.90).startswith("Refused")


def test_local_allowlist_falls_back_to_the_static_list_when_ollama_is_down(monkeypatch):
    async def down(force=False):
        raise httpx.ConnectError("refused")
    monkeypatch.setattr(model_admin, "list_installed", down)
    assert asyncio.run(model_admin.is_allowed_local_model(config.OLLAMA_DEFAULT_MODEL)) is True
    assert asyncio.run(model_admin.is_allowed_local_model("not-installed:1b")) is False


def test_a_quiet_model_gets_a_heartbeat_and_output_passes_through():
    async def slow():
        await asyncio.sleep(0.25)
        yield "token"

    out = asyncio.run(collect(with_progress(slow(), 0.1, lambda m: ("status", m), label="gemma")))
    assert out[-1] == "token"
    assert len(out) >= 2 and out[0][1].startswith("gemma evaluating prompt")
