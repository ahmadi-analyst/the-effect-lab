"""Reading raw Stata files and assembling the rows of selected series."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from causal_lab.data.registry import SeriesSpec, SourceFile
from causal_lab.data.schema import ALL_ANALYSIS_VARIABLES, BINARY_COVARIATES, RAW_TO_CANONICAL
from causal_lab.data.validation import ValidationReport, validate_source_frame

Availability = Literal["available", "partial", "unavailable"]
SERIES_COL = "series"
META_COLUMNS = ("series", "series_label", "source_file", "role", "treat")


class DataLoadError(RuntimeError):
    """Raised when a source cannot be used. ``report`` carries the details."""

    def __init__(self, message: str, report: ValidationReport | None = None):
        super().__init__(message)
        self.report = report or ValidationReport()


@dataclass(frozen=True)
class SourceData:
    source: SourceFile
    frame: pd.DataFrame
    report: ValidationReport

    def group(self, treat: int) -> pd.DataFrame:
        return self.frame.loc[self.frame["treat"] == treat]


def normalize_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename raw columns to the canonical schema and cast to analysis dtypes."""
    df = raw.rename(columns=RAW_TO_CANONICAL).copy()
    if "data_id" in df.columns:
        df = df.rename(columns={"data_id": "source_sample"})
        df["source_sample"] = df["source_sample"].astype(str)
    for col in df.columns:
        if col != "source_sample" and pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("float64")
    for col in ("treat", *BINARY_COVARIATES):
        if col in df.columns and pd.api.types.is_float_dtype(df[col]):
            vals = df[col].dropna()
            if np.all(np.isclose(vals, np.round(vals))):
                df[col] = df[col].round().astype("Int64")
    return df


def read_source(source: SourceFile, data_dir: Path) -> pd.DataFrame:
    path = Path(data_dir) / source.filename
    if not path.is_file():
        raise DataLoadError(
            f"Missing data file `{source.filename}` in `{data_dir}`. "
            "No other sample is substituted; add the file or change the data directory."
        )
    try:
        raw = pd.read_stata(path, convert_categoricals=False)
    except Exception as exc:  # pragma: no cover - depends on file corruption
        raise DataLoadError(f"Could not read `{source.filename}`: {exc}") from exc
    return normalize_frame(raw)


Reader = Callable[[SourceFile, Path], pd.DataFrame]


def load_source(source: SourceFile, data_dir: Path, reader: Reader = read_source) -> SourceData:
    """Read and validate one file. Raises ``DataLoadError`` if validation finds errors."""
    frame = reader(source, Path(data_dir))
    report = validate_source_frame(frame, source)
    if not report.ok:
        raise DataLoadError(f"`{source.filename}` failed validation.", report)
    return SourceData(source, frame, report)


def assemble(sources: Mapping[str, SourceData], specs: Sequence[SeriesSpec]) -> pd.DataFrame:
    """Stack the rows of each series, tagged with ``series`` id, label, file and role.

    Variables absent from a file stay missing for that series; nothing is imputed.
    """
    parts = []
    for spec in specs:
        part = sources[spec.source].group(spec.treat).copy()
        part[SERIES_COL] = spec.id
        part["series_label"] = spec.label
        part["source_file"] = spec.file.filename
        part["role"] = spec.role.value
        parts.append(part)
    if not parts:
        return pd.DataFrame(columns=[*META_COLUMNS, *ALL_ANALYSIS_VARIABLES])
    data = pd.concat(parts, ignore_index=True, sort=False)
    data["treat"] = data["treat"].astype("int64")
    for col in BINARY_COVARIATES:
        if col in data.columns:
            data[col] = data[col].astype("Int64")
    ordered = [c for c in (*META_COLUMNS, *ALL_ANALYSIS_VARIABLES) if c in data.columns]
    return data[ordered]


def series_availability(data: pd.DataFrame, specs: Sequence[SeriesSpec], variable: str) -> dict[str, bool]:
    """Whether each series has any non-missing value of ``variable``."""
    if variable not in data.columns:
        return {s.id: False for s in specs}
    has = data.groupby(SERIES_COL)[variable].apply(lambda s: s.notna().any())
    return {s.id: bool(has.get(s.id, False)) for s in specs}


def availability(data: pd.DataFrame, specs: Sequence[SeriesSpec], variable: str) -> Availability:
    flags = series_availability(data, specs, variable).values()
    return "available" if all(flags) else "unavailable" if not any(flags) else "partial"
