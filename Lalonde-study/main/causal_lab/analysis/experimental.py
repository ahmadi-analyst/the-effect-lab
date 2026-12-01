"""Unadjusted difference in means for a randomized experiment.

Under random assignment (and SUTVA, full compliance with assignment as
analyzed, no differential attrition) the treated-minus-control difference in
mean outcomes is an unbiased estimator of the average effect of treatment in
the experimental population. The result is labelled an *experimental
difference-in-means estimate*: it is neither an observed individual effect nor
a separately observed finite-sample ATE/ATT.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from scipy import stats

from causal_lab.analysis.descriptives import clean_numeric

Method = Literal["welch", "pooled"]
LABEL = "experimental difference-in-means estimate"


@dataclass(frozen=True)
class GroupMean:
    n: int
    mean: float
    sd: float
    se: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class DiffInMeansResult:
    outcome: str
    treated: GroupMean
    control: GroupMean
    estimate: float
    se: float
    df: float
    ci_low: float
    ci_high: float
    t_stat: float
    p_value: float
    conf_level: float
    method: Method
    label: str = LABEL

    def as_dict(self) -> dict:
        return asdict(self)


def _group_mean(x: np.ndarray, conf_level: float) -> GroupMean:
    n = len(x)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    se = sd / np.sqrt(n)
    half = stats.t.ppf(0.5 + conf_level / 2, n - 1) * se
    return GroupMean(n, mean, sd, se, mean - half, mean + half)


def difference_in_means(
    y_treated,
    y_control,
    outcome: str = "re78",
    conf_level: float = 0.95,
    method: Method = "welch",
) -> DiffInMeansResult:
    """Treated minus control mean with SE, t-based CI and two-sided test.

    ``method="welch"`` (default) allows unequal variances and uses the
    Welch-Satterthwaite degrees of freedom; ``"pooled"`` assumes equal
    variances (Student's t).
    """
    if not 0 < conf_level < 1:
        raise ValueError("conf_level must be between 0 and 1.")
    t, c = clean_numeric(y_treated), clean_numeric(y_control)
    if len(t) < 2 or len(c) < 2:
        raise ValueError("Each group needs at least 2 non-missing outcome values.")

    gt, gc = _group_mean(t, conf_level), _group_mean(c, conf_level)
    vt, vc = gt.sd**2, gc.sd**2
    nt, nc = gt.n, gc.n
    if method == "welch":
        a, b = vt / nt, vc / nc
        se = float(np.sqrt(a + b))
        df = (a + b) ** 2 / (a**2 / (nt - 1) + b**2 / (nc - 1)) if se > 0 else float(nt + nc - 2)
    elif method == "pooled":
        sp2 = ((nt - 1) * vt + (nc - 1) * vc) / (nt + nc - 2)
        se = float(np.sqrt(sp2 * (1 / nt + 1 / nc)))
        df = float(nt + nc - 2)
    else:
        raise ValueError(f"Unknown method {method!r}.")

    estimate = gt.mean - gc.mean
    if se > 0:
        t_stat = estimate / se
        p_value = float(2 * stats.t.sf(abs(t_stat), df))
        half = float(stats.t.ppf(0.5 + conf_level / 2, df) * se)
    else:  # both groups constant
        t_stat, p_value, half = np.nan, np.nan, 0.0
    return DiffInMeansResult(
        outcome=outcome, treated=gt, control=gc, estimate=float(estimate), se=se, df=float(df),
        ci_low=estimate - half, ci_high=estimate + half, t_stat=float(t_stat), p_value=p_value,
        conf_level=conf_level, method=method,
    )
