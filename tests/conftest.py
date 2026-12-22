"""Suite-wide fixtures. The suite is fully offline: HTTP clients and the
`claude` subprocess are faked (tests/fakes.py)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import config  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    """Every test gets its own DATA_DIR, so its own SQLite file."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")


CAPABILITIES_MODULE = Path(__file__).parent / "fixtures" / "capabilities"
MANIFEST = "".join(f'''
[[tool]]
id      = "ai-router.{name}"
service = "ai-router"
kind    = "read"
agents  = ["ai-bix"]
summary = "{name}"
''' for name in ("capabilities", "list_threads", "read_thread"))


def write_toggles(path: Path, off: list[str], all_off: bool = False) -> None:
    """Replaced atomically, as mcp.bix writes it."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": 1, "agents": {"ai-bix": {"all_off": all_off, "off": off}}}))
    tmp.replace(path)


@pytest.fixture(autouse=True)
def capabilities(tmp_path, monkeypatch):
    """The real gate module (a vendored copy of bix-infra's mcp/capabilities.py) over
    a manifest with every ai.Bix tool and nothing switched off. Returns the toggles path."""
    d = tmp_path / "capabilities"
    d.mkdir()
    (d / "capabilities.toml").write_text(MANIFEST)
    (d / "services.toml").write_text('[[service]]\nid = "ai-router"\nname = "ai.Bix"\n')
    toggles = d / "toggles.json"
    write_toggles(toggles, [])
    monkeypatch.setattr(config, "CAPABILITIES_MODULE_DIR", str(CAPABILITIES_MODULE))
    monkeypatch.setattr(config, "CAPABILITIES_PATH", str(d / "capabilities.toml"))
    monkeypatch.setattr(config, "SERVICES_PATH", str(d / "services.toml"))
    monkeypatch.setattr(config, "TOGGLES_PATH", str(toggles))
    return toggles


@pytest.fixture(autouse=True)
def no_tool_service(monkeypatch):
    """No shared tool service unless a test starts one (tests/test_sharedtools.py), and
    sharedtools' state (up or down, the listing cache) fresh for every test."""
    import sharedtools
    monkeypatch.setattr(config, "BIX_TOOLD_SOCKET", "")
    monkeypatch.setattr(sharedtools, "_down", None)
    monkeypatch.setattr(sharedtools, "_cache", None)
    monkeypatch.setattr(sharedtools, "_skips", set())
