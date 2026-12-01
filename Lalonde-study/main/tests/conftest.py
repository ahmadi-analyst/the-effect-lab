from pathlib import Path

import pytest

from causal_lab.config import resolve_data_dir


@pytest.fixture(scope="session")
def data_dir() -> Path:
    d = resolve_data_dir()
    if not (d / "nsw.dta").exists():
        pytest.skip(f"raw data not found in {d}")
    return d
