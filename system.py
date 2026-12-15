"""Live CPU, RAM and GPU readings for the settings panel (GET /api/system).

/proc in a container shows the whole host's CPU and memory, which is what the
panel wants. A reading that fails is None (or ok: false), never 0."""
import asyncio
import logging
from pathlib import Path

import httpx

import config
import models

log = logging.getLogger("router")

PROC = Path("/proc")
CPU_SAMPLE_S = 0.25
OLLAMA_TIMEOUT_S = 3.0

_ollama_ok = True   # last poll's outcome, so an outage logs once, not every poll


def _cpu_times() -> tuple[int, int]:
    """(idle, total) jiffies since boot, over all cores."""
    fields = (PROC / "stat").read_text().splitlines()[0].split()
    if fields[0] != "cpu":
        raise ValueError(f"unexpected first line in {PROC / 'stat'}")
    times = [int(f) for f in fields[1:9]]   # user … steal; guest time is already in user
    return times[3] + times[4], sum(times)   # idle + iowait


async def _cpu_percent() -> float | None:
    try:
        idle_0, total_0 = _cpu_times()
        await asyncio.sleep(CPU_SAMPLE_S)
        idle_1, total_1 = _cpu_times()
        busy = 1 - (idle_1 - idle_0) / (total_1 - total_0)
    except (OSError, ValueError, IndexError, ZeroDivisionError) as e:
        log.error("CPU reading FAILED: %s", e)
        return None
    return round(min(max(busy, 0.0), 1.0) * 100, 1)   # iowait can step backwards


def _ram() -> dict | None:
    try:
        lines = (PROC / "meminfo").read_text().splitlines()
        kb = {name: int(rest.split()[0]) for name, _, rest in (line.partition(":") for line in lines)}
        total, available = kb["MemTotal"], kb["MemAvailable"]
    except (OSError, ValueError, IndexError, KeyError) as e:
        log.error("RAM reading FAILED: %r", e)
        return None
    return {"used_bytes": (total - available) * 1024, "total_bytes": total * 1024}


async def _gpu() -> dict:
    global _ollama_ok
    try:
        async with models.client_factory() as client:
            r = await client.get(f"{config.OLLAMA_HOST}/api/ps", timeout=OLLAMA_TIMEOUT_S)
            r.raise_for_status()
            loaded = [{"name": str(m["name"]), "vram_bytes": int(m["size_vram"])}
                      for m in r.json()["models"] or []]
    except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError) as e:
        if _ollama_ok:
            log.warning("ollama /api/ps unavailable, GPU memory unknown: %r", e)
        _ollama_ok = False
        return {"ok": False, "message": f"Ollama unreachable: {e!r}"}
    _ollama_ok = True
    return {"ok": True, "models": loaded}


async def reading() -> dict:
    cpu, gpu = await asyncio.gather(_cpu_percent(), _gpu())
    return {"cpu_percent": cpu, "ram": _ram(), "gpu": gpu}
