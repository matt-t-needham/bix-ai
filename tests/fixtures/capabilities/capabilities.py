"""The capabilities manifest (bix-infra/capabilities.toml) and the off
switches (toggles.json): allowed = ceiling - toggles. See
plans/capabilities/PLAN.md.

Stdlib only, and no paths assumed beyond the defaults below: it's imported by
path from servers on the host and mounted read-only into containers, which
pass their own paths.

- `load()` returns the manifest's tools or raises ManifestError naming every
  problem; a caller must never act on a manifest that failed.
- `load_toggles()` / `save_toggles()` read and atomically write the switches.
- `Gate.check()` is the call-time decision every enforcement point makes.
- `check_implemented()` is the startup check a server runs on its own tools.
"""
import json
import logging
import os
import re
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "capabilities.toml"
SERVICES = REPO / "services.toml"

KINDS = ("read", "act", "sudo")
AGENTS = ("ai-bix", "claude-code")
FIELDS = {"id", "service", "kind", "agents", "summary"}
OPTIONAL = {"keep_on_without_toggles"}
VERB = re.compile(r"[a-z0-9_]+")
TOGGLES_VERSION = 1

log = logging.getLogger("capabilities")


class ManifestError(ValueError):
    pass


class ToggleError(ValueError):
    pass


@dataclass(frozen=True)
class Tool:
    id: str
    service: str
    kind: str
    agents: tuple[str, ...]
    summary: str
    # On even when the switches can't be read (act tools only).
    keep_on_without_toggles: bool = False


def _read_toml(path: Path) -> dict:
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ManifestError(f"{Path(path).name}: unreadable: {e}") from e


def services(path: Path = SERVICES) -> dict[str, str]:
    """services.toml id -> display name, in registry order."""
    out: dict[str, str] = {}
    for s in _read_toml(path).get("service", []):
        if not isinstance(s, dict) or not isinstance(s.get("id"), str):
            raise ManifestError(f"{Path(path).name}: a [[service]] has no id")
        out[s["id"]] = s.get("name") or s["id"]
    return out


def validate(data: dict, service_ids: set[str]) -> list[Tool]:
    """The manifest's tools, or ManifestError listing every problem found."""
    raw = data.get("tool", [])
    if set(data) - {"tool"} or not isinstance(raw, list):
        raise ManifestError("capabilities.toml: only [[tool]] tables are allowed")
    errs: list[str] = []
    tools: list[Tool] = []
    seen: set[str] = set()
    for n, t in enumerate(raw, 1):
        if not isinstance(t, dict):
            errs.append(f"tool #{n}: not a [[tool]] table")
            continue
        tid = t.get("id")
        where = tid if isinstance(tid, str) and tid else f"tool #{n}"
        if missing := FIELDS - set(t):
            errs.append(f"{where}: missing {sorted(missing)}")
            continue
        if unknown := set(t) - FIELDS - OPTIONAL:
            errs.append(f"{where}: unknown fields {sorted(unknown)}")
        service, kind, agents, summary = t["service"], t["kind"], t["agents"], t["summary"]
        keep_on = t.get("keep_on_without_toggles", False)
        if not isinstance(tid, str) or tid.partition(".")[0] != service \
                or not VERB.fullmatch(tid.partition(".")[2]):
            errs.append(f"{where}: id must be <service>.<verb> (verb: a-z, 0-9, _)")
        elif tid in seen:
            errs.append(f"{where}: duplicate id")
        seen.add(tid)
        if service not in service_ids:
            errs.append(f"{where}: service {service!r} is not in services.toml")
        if kind not in KINDS:
            errs.append(f"{where}: kind {kind!r} must be one of {'|'.join(KINDS)}")
        if not isinstance(agents, list) or not agents:
            errs.append(f"{where}: agents must list at least one of {list(AGENTS)}")
        elif bad := [a for a in agents if a not in AGENTS]:
            errs.append(f"{where}: unknown agents {bad}; known: {list(AGENTS)}")
        elif len(set(agents)) != len(agents):
            errs.append(f"{where}: an agent is listed twice")
        if not isinstance(summary, str) or not summary.strip():
            errs.append(f"{where}: summary must be a non-empty line")
        if not isinstance(keep_on, bool):
            errs.append(f"{where}: keep_on_without_toggles must be true or false")
        elif keep_on and kind != "act":
            # read tools are on anyway; sudo must never outlive the switches.
            errs.append(f"{where}: keep_on_without_toggles is only allowed on kind act")
        if not errs:
            tools.append(Tool(tid, service, kind, tuple(agents), summary.strip(), keep_on))
    if errs:
        raise ManifestError("capabilities.toml: " + "; ".join(errs))
    return tools


def load(manifest: Path = MANIFEST, services_path: Path = SERVICES) -> list[Tool]:
    return validate(_read_toml(manifest), set(services(services_path)))


# --- Toggles: off switches, written only by mcp.bix ---------------------------

@dataclass(frozen=True)
class AgentToggles:
    all_off: bool = False
    off: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Toggles:
    """Per agent switches. An agent the file doesn't name has nothing off."""
    agents: dict[str, AgentToggles] = field(default_factory=dict)

    def for_agent(self, agent: str) -> AgentToggles:
        return self.agents.get(agent, AgentToggles())

    def with_tool(self, agent: str, tool_id: str, on: bool) -> "Toggles":
        a = self.for_agent(agent)
        off = a.off - {tool_id} if on else a.off | {tool_id}
        return Toggles({**self.agents, agent: AgentToggles(a.all_off, frozenset(off))})

    def with_all_off(self, agent: str, all_off: bool) -> "Toggles":
        a = self.for_agent(agent)
        return Toggles({**self.agents, agent: AgentToggles(all_off, a.off)})

    def to_json(self) -> dict:
        """The file format, every known agent included."""
        return {"version": TOGGLES_VERSION, "agents": {
            ag: {"all_off": self.for_agent(ag).all_off, "off": sorted(self.for_agent(ag).off)}
            for ag in AGENTS}}


def parse_toggles(data: object, tool_ids: set[str] | None = None) -> tuple[Toggles, list[str]]:
    """Validated Toggles plus warnings (off ids not in `tool_ids`, when given),
    or ToggleError naming every problem."""
    if not isinstance(data, dict):
        raise ToggleError("toggles: not a JSON object")
    errs: list[str] = []
    if unknown := set(data) - {"version", "agents"}:
        errs.append(f"unknown keys {sorted(unknown)}")
    version = data.get("version")
    # type() not isinstance(): JSON true is a bool, and bool is an int.
    if type(version) is not int or version != TOGGLES_VERSION:
        errs.append(f"version must be {TOGGLES_VERSION}, got {version!r}")
    raw_agents = data.get("agents")
    agents: dict[str, AgentToggles] = {}
    warnings: list[str] = []
    if not isinstance(raw_agents, dict):
        errs.append("agents must be an object")
        raw_agents = {}
    for agent, entry in raw_agents.items():
        if agent not in AGENTS:
            errs.append(f"unknown agent {agent!r}; known: {list(AGENTS)}")
            continue
        if not isinstance(entry, dict):
            errs.append(f"{agent}: not an object")
            continue
        if unknown := set(entry) - {"all_off", "off"}:
            errs.append(f"{agent}: unknown keys {sorted(unknown)}")
        all_off, off = entry.get("all_off"), entry.get("off")
        if not isinstance(all_off, bool):
            errs.append(f"{agent}: all_off must be true or false")
        if not isinstance(off, list) or not all(isinstance(t, str) for t in off):
            errs.append(f"{agent}: off must be a list of tool ids")
            continue
        if tool_ids is not None:
            warnings += [f"{agent}: off names unknown tool {t!r}"
                         for t in sorted(set(off) - tool_ids)]
        if isinstance(all_off, bool):
            agents[agent] = AgentToggles(all_off, frozenset(off))
    if errs:
        raise ToggleError("toggles: " + "; ".join(errs))
    return Toggles(agents), warnings


def load_toggles(path: Path, tool_ids: set[str] | None = None) -> tuple[Toggles, list[str]]:
    """parse_toggles() of the file at `path`. Missing, unreadable or invalid
    raises ToggleError."""
    try:
        with open(path, "rb") as f:
            data = json.load(f)
    except FileNotFoundError as e:
        raise ToggleError(f"toggles: {Path(path).name} is missing") from e
    except (OSError, ValueError) as e:  # ValueError covers JSON and UTF-8 decoding
        raise ToggleError(f"toggles: {Path(path).name} unreadable: {e}") from e
    return parse_toggles(data, tool_ids)


def save_toggles(path: Path, toggles: Toggles) -> None:
    """Write atomically: a temp file in the same directory, fsync, rename over.
    Readers see the old file or the new one, never a partial one."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(toggles.to_json(), f, indent=1)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass  # already renamed or never created: nothing to clean up
        raise
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)  # make the rename itself durable
    finally:
        os.close(dfd)


# --- Enforcement ---------------------------------------------------------------

def _stamp(path: Path) -> tuple | None:
    """What changes when a file does: an atomic replace gives a new inode."""
    try:
        s = os.stat(path)
    except OSError:
        return None
    return (s.st_ino, s.st_mtime_ns, s.st_size)


class Gate:
    """allowed = ceiling - toggles, for one agent, decided on every call.

    Files are re-read whenever they change (inode, mtime or size), so a switch
    flipped on mcp.bix applies to the next call without a restart. Failures
    are logged once per change of state: ERROR on entering it, INFO on
    recovering.
    """

    def __init__(self, agent: str, manifest_path: Path, services_path: Path,
                 toggles_path: Path) -> None:
        if agent not in AGENTS:
            raise ValueError(f"unknown agent {agent!r}; known: {list(AGENTS)}")
        self.agent = agent
        self.manifest_path = Path(manifest_path)
        self.services_path = Path(services_path)
        self.toggles_path = Path(toggles_path)
        self._manifest_stamp: tuple | None = None  # never equals a real stamp pair
        self._tools: dict[str, Tool] | None = None
        self._manifest_err: str | None = None
        self._toggles_stamp: tuple | None = None
        self._toggles: Toggles | None = None
        self._toggles_err: str | None = None
        self._state: str | None = None  # last logged problem, "" when healthy
        self._warned: tuple[str, ...] = ()

    def _refresh(self) -> None:
        mstamp = (_stamp(self.manifest_path), _stamp(self.services_path))
        if mstamp != self._manifest_stamp:
            self._manifest_stamp = mstamp
            try:
                self._tools = {t.id: t for t in load(self.manifest_path, self.services_path)}
                self._manifest_err = None
            except ManifestError as e:
                self._tools, self._manifest_err = None, str(e)
            self._toggles_stamp = None  # unknown-id warnings depend on the manifest
        tstamp = _stamp(self.toggles_path)
        if tstamp is None or tstamp != self._toggles_stamp:
            self._toggles_stamp = tstamp
            try:
                ids = set(self._tools) if self._tools is not None else None
                self._toggles, warnings = load_toggles(self.toggles_path, ids)
                self._toggles_err = None
            except ToggleError as e:
                self._toggles, self._toggles_err, warnings = None, str(e), []
            if tuple(warnings) != self._warned:
                self._warned = tuple(warnings)
                for w in warnings:
                    log.warning("%s: %s", self.agent, w)
        self._log_state()

    def _log_state(self) -> None:
        if self._manifest_err:
            state = f"manifest invalid, every tool refused: {self._manifest_err}"
        elif self._toggles_err:
            state = (f"switches unreadable, act and sudo tools refused "
                     f"(read and kept-on tools allowed): {self._toggles_err}")
        else:
            state = ""
        if state == self._state:
            return
        if state:
            log.error("%s gate FAILED: %s", self.agent, state)
        elif self._state:
            log.info("%s gate recovered: manifest and switches valid again", self.agent)
        self._state = state

    def check(self, tool_id: str) -> tuple[bool, str]:
        """(allowed, reason) for this agent calling `tool_id` now."""
        self._refresh()
        return decide(self._tools, self._toggles, self.agent, tool_id)


def decide(tools: dict[str, Tool] | None, toggles: Toggles | None, agent: str,
           tool_id: str) -> tuple[bool, str]:
    """The rule, on already-loaded data. `tools` None: the manifest failed;
    `toggles` None: the switches are missing or invalid (fail closed)."""
    if tools is None:
        return False, "refused: the capabilities manifest is invalid"
    tool = tools.get(tool_id)
    if tool is None:
        return False, f"refused: {tool_id} is not in the capabilities manifest"
    if agent not in tool.agents:
        return False, f"refused: {tool_id} is not available to {agent}"
    if toggles is None:
        if tool.kind == "read":
            return True, "allowed: read tool (switches unreadable)"
        if tool.kind == "act" and tool.keep_on_without_toggles:
            return True, "allowed: kept on (switches unreadable)"
        return False, f"refused: switches unreadable, {tool.kind} tools are off"
    a = toggles.for_agent(agent)
    if a.all_off:
        return False, f"refused: every tool is switched off for {agent}"
    if tool_id in a.off:
        return False, f"refused: {tool_id} is switched off for {agent}"
    return True, "allowed"


def check_implemented(agent: str, implemented: dict[str, str], manifest_path: Path,
                      services_path: Path) -> list[str]:
    """Problems with a server's own tools (id -> kind) against the manifest:
    missing from it, a different kind, or `agent` not in the tool's ceiling.
    An invalid manifest is itself the one problem returned."""
    try:
        tools = {t.id: t for t in load(manifest_path, services_path)}
    except ManifestError as e:
        return [f"manifest invalid: {e}"]
    problems = []
    for tid, kind in sorted(implemented.items()):
        t = tools.get(tid)
        if t is None:
            problems.append(f"{tid}: implemented but not in the capabilities manifest")
            continue
        if t.kind != kind:
            problems.append(f"{tid}: implemented as {kind} but the manifest says {t.kind}")
        if agent not in t.agents:
            problems.append(f"{tid}: implemented for {agent} but the manifest gives it only to "
                            f"{', '.join(t.agents)}")
    return problems
