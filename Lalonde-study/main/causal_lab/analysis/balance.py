"""Covariate balance: standardized mean differences (SMD).

Convention
----------
SMD = (mean_reference - mean_comparison) / sqrt((s_ref^2 + s_cmp^2) / 2)

* Continuous: s^2 is the sample variance (ddof=1) within each group.
* Binary: s^2 = p (1 - p) within each group.
* The denominator uses the *pooled pre-analysis group SDs* of the two groups
  being compared (unweighted, unmatched). It is held fixed so later phases
  (matching, weighting) can be compared on the same scale.

The reference is usually a treated group, so a positive SMD means the treated
group has the higher mean. An SMD describes how different two groups'
covariate distributions are. It is not a causal effect, and balance on observed
covariates says nothing about unobserved ones.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from causal_lab.analysis.descriptives import clean_numeric

MIN_GROUP_N = 2


def smd(reference: pd.Series, comparison: pd.Series, binary: bool) -> dict[str, float | str]:
    """SMD and its ingredients for one variable. ``flag`` explains NaN results."""
    t, c = clean_numeric(reference), clean_numeric(comparison)
    out: dict[str, float | str] = {"n_ref": len(t), "n_cmp": len(c), "flag": ""}
    nan = float("nan")
    if len(t) < MIN_GROUP_N or len(c) < MIN_GROUP_N:
        flag = "not measured in one group" if (len(t) == 0 or len(c) == 0) else f"fewer than {MIN_GROUP_N} values in a group"
        return out | {"mean_ref": nan, "mean_cmp": nan, "sd_ref": nan, "sd_cmp": nan,
                      "diff": nan, "smd": nan, "variance_ratio": nan, "flag": flag}
    mt, mc = float(t.mean()), float(c.mean())
    if binary:
        vt, vc = mt * (1 - mt), mc * (1 - mc)
    else:
        vt, vc = float(t.var(ddof=1)), float(c.var(ddof=1))
    denom = np.sqrt((vt + vc) / 2)
    diff = mt - mc
    if denom == 0:
        value = 0.0 if diff == 0 else nan
        flag = "zero variance in both groups" + ("" if diff == 0 else " with different constants")
    else:
        value, flag = diff / denom, ""
    vr = vt / vc if (not binary and vc > 0) else nan
    return out | {"mean_ref": mt, "mean_cmp": mc, "sd_ref": float(np.sqrt(vt)), "sd_cmp": float(np.sqrt(vc)),
                  "diff": diff, "smd": value, "variance_ratio": vr, "flag": flag}


def balance_table(
    df: pd.DataFrame,
    variables: Iterable[str],
    binary_vars: Iterable[str],
    *,
    reference: str,
    comparisons: Mapping[str, str],
    group_col: str = "series",
) -> pd.DataFrame:
    """Long table: one row per (comparison group, variable) with SMD vs the reference group.

    ``comparisons`` maps group id -> label; the reference must not be among them.
    """
    if reference in comparisons:
        raise ValueError("The reference group cannot also be a comparison group.")
    binary_set = set(binary_vars)
    ref_rows = df.loc[df[group_col] == reference]
    rows = []
    for gid, label in comparisons.items():
        cmp_rows = df.loc[df[group_col] == gid]
        for var in variables:
            ref_vals = ref_rows[var] if var in df.columns else pd.Series(dtype=float)
            cmp_vals = cmp_rows[var] if var in df.columns else pd.Series(dtype=float)
            res = smd(ref_vals, cmp_vals, var in binary_set)
            rows.append({"comparison_id": gid, "comparison": label, "variable": var, "binary": var in binary_set, **res})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["abs_smd"] = out["smd"].abs()
    return out
