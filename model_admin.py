"""Ollama model listing: what's installed (and loaded), behind the local
model picker and the `local` mode allowlist. Cached 30 s; config read at
call time so tests can monkeypatch."""
import logging
import time

import httpx

import config

log = logging.getLogger("router")

_CACHE_TTL_S = 30.0
_cache: dict = {"ts": 0.0, "models": None}


def invalidate_cache() -> None:
    _cache.update(models=None, ts=0.0)


async def _fetch_installed() -> list[dict]:
    """/api/tags merged with /api/ps. Raises when Ollama is unreachable."""
    async with httpx.AsyncClient(timeout=5.0) as client:
        tags = (await client.get(f"{config.OLLAMA_HOST}/api/tags")).json()
        try:
            ps = (await client.get(f"{config.OLLAMA_HOST}/api/ps")).json()
        except (httpx.HTTPError, ValueError) as e:
            # Loaded-state is a nicety; the list itself is what matters.
            log.warning("ollama /api/ps unavailable, loaded state unknown: %s", e)
            ps = {}
    loaded = {m.get("name"): m for m in ps.get("models") or []}
    return [{"name": m.get("name", ""), "size": m.get("size", 0),
             "loaded": m.get("name") in loaded,
             "size_vram": loaded.get(m.get("name"), {}).get("size_vram", 0)}
            for m in tags.get("models") or []]


async def list_installed(force: bool = False) -> list[dict]:
    if (not force and _cache["models"] is not None
            and time.monotonic() - _cache["ts"] < _CACHE_TTL_S):
        return _cache["models"]
    models = await _fetch_installed()
    _cache.update(models=models, ts=time.monotonic())
    return models


async def is_allowed_local_model(model: str) -> bool:
    """Any installed model. Falls back to the static list when Ollama is
    unreachable, so an outage never blocks choosing the default."""
    try:
        models = await list_installed()
    except (httpx.HTTPError, OSError, ValueError) as e:
        log.warning("ollama unreachable for the model allowlist (%s), using the static list", e)
        return model in config.OLLAMA_FALLBACK_MODELS
    names = {m["name"] for m in models}
    return model in names or f"{model}:latest" in names
