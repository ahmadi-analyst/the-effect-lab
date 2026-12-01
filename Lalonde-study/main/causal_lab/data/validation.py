"""Validation of raw source frames and assembled analysis tables.

Validation never alters data. It produces a list of issues:
``error`` (the sample cannot be used), ``warning`` (usable but differs from
expectations) and ``info`` (worth knowing, e.g. duplicated rows).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from causal_lab.data.registry import SourceFile
from causal_lab.data.schema import ALL_ANALYSIS_VARIABLES, BINARY_COVARIATES

Level = Literal["error", "warning", "info"]


@dataclass(frozen=True)
class Issue:
    level: Level
    message: str
    source: str = ""


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)

    def add(self, level: Level, message: str, source: str = "") -> None:
        self.issues.append(Issue(level, message, source))

    def extend(self, other: "ValidationReport") -> None:
        self.issues.extend(other.issues)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors


def required_columns(source: SourceFile) -> tuple[str, ...]:
    cols = ["treat", *ALL_ANALYSIS_VARIABLES]
    if not source.has_re74:
        cols.remove("re74")
    return tuple(cols)


def validate_source_frame(df: pd.DataFrame, source: SourceFile) -> ValidationReport:
    """Check a normalized (renamed) raw frame against its registry entry."""
    rep = ValidationReport()
    name = source.filename

    missing = [c for c in required_columns(source) if c not in df.columns]
    if missing:
        rep.add("error", f"Missing required variable(s): {', '.join(missing)}.", name)
        return rep
    if not source.has_re74 and "re74" in df.columns:
        rep.add("warning", "File unexpectedly contains `re74`; the registry says it should not.", name)

    treat_values = set(pd.unique(df["treat"].dropna()))
    if not treat_values <= {0, 1}:
        rep.add("error", f"`treat` has values other than 0/1: {sorted(treat_values)}.", name)
    expected_treat = set(source.expected_counts)
    if treat_values and not treat_values <= expected_treat:
        rep.add("error", f"`treat` values {sorted(treat_values)} not expected for this file ({sorted(expected_treat)}).", name)

    for col in BINARY_COVARIATES:
        bad = set(pd.unique(df[col].dropna())) - {0, 1}
        if bad:
            rep.add("error", f"Binary variable `{col}` has non-0/1 values: {sorted(bad)[:5]}.", name)

    numeric_cols = [c for c in required_columns(source)]
    non_numeric = [c for c in numeric_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        rep.add("error", f"Non-numeric variable(s): {', '.join(non_numeric)}.", name)
        return rep

    for col in ("re74", "re75", "re78"):
        if col in df.columns and (df[col] < 0).any():
            rep.add("warning", f"`{col}` has {(df[col] < 0).sum()} negative value(s).", name)

    n_missing = df[list(numeric_cols)].isna().sum()
    for col, n in n_missing[n_missing > 0].items():
        rep.add("warning", f"`{col}` has {n} missing value(s); they are kept as missing, not imputed.", name)

    counts = df["treat"].value_counts().to_dict()
    for t, expected in source.expected_counts.items():
        actual = int(counts.get(t, 0))
        if actual != expected:
            rep.add(
                "warning",
                f"treat={t}: {actual} rows, but the NBER-published count is {expected}. Computed counts are used.",
                name,
            )

    dup = int(df.duplicated(subset=list(numeric_cols)).sum())
    if dup:
        rep.add(
            "info",
            f"{dup} row(s) duplicate another row on every variable. With few, coarse variables this can occur "
            "for distinct people (e.g. zero earnings); rows are kept.",
            name,
        )
    return rep

