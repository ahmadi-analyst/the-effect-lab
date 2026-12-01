"""Locating the raw data directory.

Resolution order (first match wins):
1. an explicit ``override`` argument,
2. the ``CAUSAL_LAB_DATA_DIR`` environment variable,
3. ``data_dir`` in ``causal_lab.toml`` at the project root (relative paths are
   resolved against the project root),
4. ``<project root>/../data`` - the code lives in ``Lalonde-study/main`` and
   the raw files in ``Lalonde-study/data``.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = (PROJECT_ROOT.parent / "data").resolve()
CONFIG_FILE = PROJECT_ROOT / "causal_lab.toml"
ENV_VAR = "CAUSAL_LAB_DATA_DIR"


def _from_config_file(config_file: Path) -> Path | None:
    if not config_file.is_file():
        return None
    with config_file.open("rb") as fh:
        value = tomllib.load(fh).get("data_dir")
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else (config_file.parent / path)


def resolve_data_dir(override: str | Path | None = None, config_file: Path = CONFIG_FILE) -> Path:
    """Return the directory holding the raw ``.dta`` files (not checked for existence)."""
    if override:
        return Path(override).expanduser().resolve()
    env = os.environ.get(ENV_VAR)
    if env:
        return Path(env).expanduser().resolve()
    from_file = _from_config_file(config_file)
    if from_file is not None:
        return from_file.resolve()
    return DEFAULT_DATA_DIR
