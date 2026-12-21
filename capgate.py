"""The per-agent tool switches from mcp.bix.computer: allowed = ceiling - toggles
(bix-infra/plans/capabilities/PLAN.md).

The rule itself lives in bix-infra's shared `capabilities.py`, mounted
read-only into the container and loaded here by path (config.CAPABILITIES_*).
This module maps ai.Bix's tools to their manifest ids, runs the startup check,
and answers "may this tool run now?" on every call.

Fails closed: if the settings are unset or the module can't load, every tool is
refused (ai.Bix has no keep-on tools) and chat goes on without them.
"""
import importlib.util
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import config
import protools

log = logging.getLogger("router")

AGENT = "ai-bix"
SERVICE = "ai-router"   # the services.toml key every ai.Bix tool id starts with


class Gate(Protocol):
    def check(self, tool_id: str) -> tuple[bool, str]: ...


class _Closed:
    """Every tool refused, with one reason."""

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def check(self, tool_id: str) -> tuple[bool, str]:
        return False, f"refused: {self.reason}"


_gate: Gate = _Closed("ai.Bix hasn't loaded its tool switches yet")


def tool_id(name: str) -> str:
    return f"{SERVICE}.{name}"


def implemented() -> dict[str, str]:
    """Manifest id -> kind for every tool ai.Bix exposes (apptools + protools)."""
    return {tool_id(t.spec.name): t.kind for t in protools.defined()}


def load() -> None:
    """Called at startup. Never raises: a failure logs ERROR and refuses every tool."""
    global _gate
    _gate = _build()


def _build() -> Gate:
    settings = {"CAPABILITIES_MODULE_DIR": config.CAPABILITIES_MODULE_DIR,
                "CAPABILITIES_PATH": config.CAPABILITIES_PATH,
                "SERVICES_PATH": config.SERVICES_PATH, "TOGGLES_PATH": config.TOGGLES_PATH}
    if unset := [k for k, v in settings.items() if not v]:
        log.error("capabilities gate FAILED: %s unset; every tool refused", ", ".join(unset))
        return _Closed("ai.Bix couldn't load its tool switches")
    manifest, services = Path(config.CAPABILITIES_PATH), Path(config.SERVICES_PATH)
    try:
        path = Path(config.CAPABILITIES_MODULE_DIR) / "capabilities.py"
        spec = importlib.util.spec_from_file_location("bix_capabilities", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"no module at {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # The module is outside the package, so its attributes are untyped here;
        # these annotations are the contract we rely on (bix-infra mcp/capabilities.py).
        make_gate: Callable[[str, Path, Path, Path], Gate] = module.Gate
        check_implemented: Callable[[str, dict[str, str], Path, Path], list[str]] = \
            module.check_implemented
        gate = make_gate(AGENT, manifest, services, Path(config.TOGGLES_PATH))
        problems = check_implemented(AGENT, implemented(), manifest, services)
    except Exception:
        # Deliberately broad: loading foreign code can fail in any way, and none
        # of them may stop the app. Logged, and every tool is refused.
        log.exception("capabilities gate FAILED: couldn't load %s; every tool refused",
                      config.CAPABILITIES_MODULE_DIR)
        return _Closed("ai.Bix couldn't load its tool switches")
    for p in problems:
        log.error("capabilities manifest ERROR: %s", p)
    return gate


def refusal(name: str) -> str | None:
    """None if tool `name` may run now; otherwise the error the model is shown.
    Names that aren't ai.Bix tools pass through, to be reported as unknown."""
    if name not in {t.spec.name for t in protools.defined()}:
        return None
    tid = tool_id(name)
    try:
        allowed, reason = _gate.check(tid)
    except Exception:
        # Deliberately broad: the check is foreign code; any failure refuses (fails closed).
        log.exception("capabilities gate FAILED on a check tool=%s; refused", tid)
        allowed, reason = False, "refused: the switch check failed"
    if allowed:
        return None
    log.warning("tool call REFUSED by mcp.bix switches tool=%s", tid)
    return (f"Not run: {name} is switched off on mcp.bix.computer "
            f"({reason.removeprefix('refused: ')}).")


def offered(name: str) -> bool:
    """Whether to list tool `name` now. A courtesy only: calls are checked again."""
    try:
        return _gate.check(tool_id(name))[0]
    except Exception:
        # Deliberately broad, as in refusal(): fail closed, and say so.
        log.exception("capabilities gate FAILED on a listing tool=%s; left out", tool_id(name))
        return False
