"""Descriptive summaries of variables by group.

These describe the data only; none of them is an estimate of a causal effect.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy import stats

GROUP_COL = "series"  # column identifying the group/series of each row


def clean_numeric(values: pd.Series | np.ndarray) -> np.ndarray:
    arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
    return arr[~np.isnan(arr)]


def describe_continuous(values: pd.Series) -> dict[str, float]:
    """N, missing, mean, SD (ddof=1), quartiles, min/max and share of exact zeros."""
    n_total = len(values)
    x = clean_numeric(values)
    n = len(x)
    out: dict[str, float] = {"n": n, "missing": n_total - n}
    if n == 0:
        return out | {k: float("nan") for k in ("mean", "sd", "min", "q1", "median", "q3", "max", "share_zero")}
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return out | {
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)) if n > 1 else np.nan,
        "min": float(x.min()),
        "q1": float(q1),
        "median": float(med),
        "q3": float(q3),
        "max": float(x.max()),
        "share_zero": float((x == 0).mean()),
    }


def describe_binary(values: pd.Series) -> dict[str, float]:
    """N, missing, count of ones and proportion."""
    n_total = len(values)
    x = clean_numeric(values)
    n = len(x)
    ones = int((x == 1).sum())
    return {
        "n": n,
        "missing": n_total - n,
        "count": ones,
        "proportion": ones / n if n else np.nan,
        "sd": float(np.sqrt((ones / n) * (1 - ones / n))) if n else np.nan,
    }


def summary_by_group(
    df: pd.DataFrame,
    variable: str,
    binary: bool,
    groups: Mapping[str, str],
    group_col: str = GROUP_COL,
) -> pd.DataFrame:
    """One row per group (in the order of ``groups``: id -> label) with descriptive statistics."""
    describe = describe_binary if binary else describe_continuous
    rows = []
    for g, label in groups.items():
        values = df.loc[df[group_col] == g, variable] if variable in df.columns else pd.Series(dtype=float)
        rows.append({"group": label, "group_id": g, **describe(values)})
    return pd.DataFrame(rows)


def binary_counts(df: pd.DataFrame, variable: str, groups: Mapping[str, str], group_col: str = GROUP_COL) -> pd.DataFrame:
    """Counts and within-group proportions of each value (0/1) by group."""
    rows = []
    for g, label in groups.items():
        x = clean_numeric(df.loc[df[group_col] == g, variable])
        n = len(x)
        for value in (0, 1):
            count = int((x == value).sum())
            rows.append({"group": label, "group_id": g, "value": value, "count": count, "n": n,
                         "proportion": count / n if n else np.nan})
    return pd.DataFrame(rows)


def shared_bin_edges(arrays: list[np.ndarray], bins: int) -> np.ndarray:
    """Common histogram edges so groups are binned identically."""
    pooled = np.concatenate([a for a in arrays if len(a)]) if any(len(a) for a in arrays) else np.array([0.0])
    lo, hi = float(pooled.min()), float(pooled.max())
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    return np.linspace(lo, hi, bins + 1)


def histogram(values: pd.Series, edges: np.ndarray) -> pd.DataFrame:
    """Counts and percent of the group's non-missing values per bin."""
    x = clean_numeric(values)
    counts, _ = np.histogram(x, bins=edges)
    n = len(x)
    return pd.DataFrame({
        "left": edges[:-1],
        "right": edges[1:],
        "count": counts,
        "percent": counts / n * 100 if n else np.full(len(counts), np.nan),
    })


def ecdf(values: pd.Series) -> pd.DataFrame:
    """Empirical CDF points (x sorted, F(x) = share of values <= x)."""
    x = np.sort(clean_numeric(values))
    n = len(x)
    return pd.DataFrame({"x": x, "F": np.arange(1, n + 1) / n if n else np.array([])})


def kde_curve(values: pd.Series, grid: np.ndarray) -> np.ndarray | None:
    """Gaussian KDE (Scott's bandwidth) evaluated on ``grid``; None if not estimable."""
    x = clean_numeric(values)
    if len(x) < 2 or np.ptp(x) == 0:
        return None
    try:
        return stats.gaussian_kde(x)(grid)
    except np.linalg.LinAlgError:
        return None
