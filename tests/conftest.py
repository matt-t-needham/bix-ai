"""Suite-wide fixtures. The suite is fully offline: HTTP clients and the
`claude` subprocess are faked (tests/fakes.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import config  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    """Every test gets its own DATA_DIR, so its own SQLite file."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
