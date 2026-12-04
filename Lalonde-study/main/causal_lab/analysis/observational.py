"""Unadjusted observational comparisons next to the experimental benchmark (Phase 2).

For one experimental sample (original NSW or D&W) with treated group T and randomized control C, and
observational control files O_1..O_k (CPS-SSA, PSID):

* experimental benchmark      = mean(Y | T) - mean(Y | C)
* unadjusted estimate for O_j = mean(Y | T) - mean(Y | O_j)
* benchmark discrepancy       = (unadjusted estimate) - (benchmark) = mean(Y | C) - mean(Y | O_j)

The treated mean cancels in the discrepancy, so it is simply the difference between the randomized
control mean and the observational control mean. C and O_j are independent samples, which gives the
discrepancy its own Welch/pooled SE and CI (``discrepancy_result``).

Every number uses ``analysis.experimental.difference_in_means``, so the benchmark is the same calculation
as on the Experimental benchmark page. Observational differences are **unadjusted associations**: no
covariates are adjusted for and no causal interpretation is implied. The discrepancy is the gap to the
benchmark in this sample, not a directly observed population bias.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from causal_lab.analysis.experimental import LABEL as BENCHMARK_LABEL
from causal_lab.analysis.experimental import DiffInMeansResult, Method, difference_in_means

UNADJUSTED_LABEL = "unadjusted observational difference in means (association)"
DISCREPANCY_LABEL = "benchmark discrepancy"
Kind = Literal["experimental", "observational"]


@dataclass(frozen=True)
class ComparisonEstimate:
    """Treated vs one comparison group."""

    id: str        # series id of the comparison group, e.g. "nsw:0" or "cps:0"
    label: str     # display name of the comparison group
    kind: Kind
    result: DiffInMeansResult
    # Observational rows only: estimate - benchmark, with its own SE/CI (randomized control vs this group).
    discrepancy_result: DiffInMeansResult | None = None

    @property
    def estimand_label(self) -> str:
        return BENCHMARK_LABEL if self.kind == "experimental" else UNADJUSTED_LABEL

    @property
    def discrepancy(self) -> float:
        return self.discrepancy_result.estimate if self.discrepancy_result else float("nan")


@dataclass(frozen=True)
class UnadjustedComparison:
    treated_label: str
    benchmark: ComparisonEstimate
    observational: tuple[ComparisonEstimate, ...]
    conf_level: float
    method: Method
    outcome: str
    # Comparison groups that could not be estimated: id -> reason.
    skipped: Mapping[str, str] = field(default_factory=dict)

    @property
    def rows(self) -> list[ComparisonEstimate]:
        return [self.benchmark, *self.observational]

    def to_frame(self) -> pd.DataFrame:
        """One row per comparison, benchmark first (LaLonde-style table, plus SDs, SE and CIs)."""
        pct = f"{self.conf_level:.0%}"
        nan = float("nan")
        out = []
        for row in self.rows:
            r, d = row.result, row.discrepancy_result
            out.append({
                "comparison_group": row.label,
                "design": row.kind,
                "estimand": row.estimand_label,
                "treated_group": self.treated_label,
                "treated_n": r.treated.n,
                "control_n": r.control.n,
                "mean_treated": r.treated.mean,
                "mean_control": r.control.mean,
                "sd_treated": r.treated.sd,
                "sd_control": r.control.sd,
                "difference": r.estimate,
                "se": r.se,
                f"ci_low_{pct}": r.ci_low,
                f"ci_high_{pct}": r.ci_high,
                "discrepancy": d.estimate if d else nan,
                "discrepancy_se": d.se if d else nan,
                f"discrepancy_ci_low_{pct}": d.ci_low if d else nan,
                f"discrepancy_ci_high_{pct}": d.ci_high if d else nan,
                "se_method": self.method,
                "outcome": self.outcome,
            })
        return pd.DataFrame(out)


def unadjusted_comparisons(
    df: pd.DataFrame,
    *,
    treated: str,
    benchmark: str,
    comparisons: Mapping[str, str],
    labels: Mapping[str, str],
    outcome: str = "re78",
    conf_level: float = 0.95,
    method: Method = "welch",
    group_col: str = "series",
) -> UnadjustedComparison:
    """Benchmark (treated vs randomized control) and one unadjusted estimate per observational group.

    ``df`` is a long frame with one row per person and ``group_col`` identifying the group.
    ``treated`` and ``benchmark`` are group ids from the same experimental sample; ``comparisons`` maps
    observational group id -> label. A group that cannot be estimated (fewer than 2 outcome values) is
    reported in ``skipped``; a benchmark that cannot be estimated raises ``ValueError``.
    """
    if treated == benchmark or treated in comparisons or benchmark in comparisons:
        raise ValueError("Treated, benchmark control and observational groups must be distinct groups.")

    def y(gid: str) -> np.ndarray:
        return df.loc[df[group_col] == gid, outcome].to_numpy(dtype="float64", na_value=np.nan)

    def dim(a: np.ndarray, b: np.ndarray) -> DiffInMeansResult:
        return difference_in_means(a, b, outcome=outcome, conf_level=conf_level, method=method)

    y_t, y_c = y(treated), y(benchmark)
    bench = ComparisonEstimate(benchmark, labels.get(benchmark, benchmark), "experimental", dim(y_t, y_c))
    rows, skipped = [], {}
    for gid, label in comparisons.items():
        y_o = y(gid)
        try:
            rows.append(ComparisonEstimate(gid, label, "observational", dim(y_t, y_o),
                                           discrepancy_result=dim(y_c, y_o)))
        except ValueError as exc:
            skipped[gid] = str(exc)
    return UnadjustedComparison(labels.get(treated, treated), bench, tuple(rows), conf_level, method, outcome, skipped)
