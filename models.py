"""Model choice: which (mode, model) pairs are allowed, the provider for a
mode, advisory cost, and the catalogue behind GET /api/models.

Modes: local (Ollama), pro (claude CLI on the subscription), api (Claude
per-token), openrouter. Local-first: the default is the local model.
`client_factory` and `pro_spawn` are looked up at call time so tests can
swap the network and the subprocess.
"""
import asyncio

import httpx

import apptools
import config
import model_admin
import openrouter
from streaming import providers
from streaming.events import Provider
from streaming.pro import ProProvider

MODES = ("local", "pro", "api", "openrouter")

client_factory = providers.default_client
pro_spawn = asyncio.create_subprocess_exec


def default() -> dict:
    return {"mode": config.DEFAULT_MODE, "model": config.DEFAULT_MODEL}


async def refusal(mode: str, model: str) -> tuple[int, str] | None:
    """(status, message) when this pair can't be used, else None."""
    if mode not in MODES:
        return 400, f"Unknown mode: {mode}"
    if mode in ("api", "pro") and model not in config.CLAUDE_MODELS:
        return 400, f"Model not permitted: {model}"
    if mode == "api" and not config.ANTHROPIC_API_KEY:
        return 503, "The Claude API key is not configured"
    if mode == "local" and not await model_admin.is_allowed_local_model(model):
        return 400, f"Model not permitted: {model}"
    if mode == "openrouter":
        if not openrouter.configured():
            return 503, "OpenRouter is not configured"
        if not openrouter.is_valid_model_id(model):
            return 400, f"Model not permitted: {model}"
    return None


def provider_for(mode: str, run: apptools.RunContext | None) -> Provider:
    factory = lambda: client_factory()  # noqa: E731  (late-bound for tests)
    if mode == "local":
        return providers.ollama_provider(factory)
    if mode == "api":
        return providers.AnthropicProvider(config.ANTHROPIC_API_KEY, client_factory=factory)
    if mode == "openrouter":
        return providers.OpenRouterProvider(headers=openrouter.headers(), client_factory=factory)
    return ProProvider(run, spawn=lambda *a, **kw: pro_spawn(*a, **kw))


def claude_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    _, rate_in, rate_out = config.CLAUDE_MODELS.get(model, ("", 0.0, 0.0))
    return round((input_tokens * rate_in + output_tokens * rate_out) / 1e6, 6)


async def catalogue(spent_today_openrouter: float) -> dict:
    claude = [{"id": mid, "name": name} for mid, (name, _, _) in config.CLAUDE_MODELS.items()]
    try:
        local: dict = {"ok": True, "models": [{"name": m["name"], "loaded": m["loaded"]}
                                               for m in await model_admin.list_installed()]}
    except (httpx.HTTPError, OSError, ValueError) as e:
        local = {"ok": False, "message": f"Ollama unreachable: {e}",
                 "models": [{"name": n, "loaded": False} for n in config.OLLAMA_FALLBACK_MODELS]}
    out: dict = {"default": default(), "local": local, "pro": {"models": claude},
                 "api": {"configured": bool(config.ANTHROPIC_API_KEY), "models": claude}}
    if openrouter.configured():
        models, source = await openrouter.list_models()
        out["openrouter"] = {"configured": True, "source": source,
                             "default": config.OPENROUTER_DEFAULT_MODEL, "models": models}
    else:
        out["openrouter"] = {"configured": False, "models": []}
    out["openrouter"]["spend"] = {"today_usd": spent_today_openrouter,
                                  "day_cap_usd": config.OPENROUTER_MAX_USD_PER_DAY,
                                  "request_cap_usd": config.OPENROUTER_MAX_USD_PER_REQUEST}
    return out
