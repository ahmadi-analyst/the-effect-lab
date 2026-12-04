"""Regression adjustment for NSW treated vs one observational control group (Phase 3).

Two estimators, both fitted on *NSW treated + one CPS-SSA/PSID file only*; the randomized NSW control never
enters a fit (it gives the experimental benchmark, computed elsewhere with ``difference_in_means``).

A. Pooled OLS (LaLonde-style regression adjustment)::

       Y_i = b0 + tau T_i + b' X_i [+ squared terms] [+ g' (T_i * X_i)] + e_i

   ``tau`` is a regression coefficient. Without interactions it is the regression-adjusted treated-control
   difference. With treatment interactions it is the difference at X = 0, so an *average* effect is also reported:
   ``tau + g' mean_T(X)``, standardized over the treated (a linear combination with its own robust SE).

B. Regression-based ATT (control-only outcome model)::

       m0(x) = E[Y | T = 0, X = x]  fitted on the observational controls only (no treatment term)
       ATT_reg = mean over treated of [Y_i - m0_hat(X_i)]

   The CI is a percentile bootstrap that resamples treated and controls separately and refits m0 each time.

Neither estimate is causal by construction: both need no unobserved confounding, overlap and a correct model.
Missing covariate values are handled by listwise deletion and always reported; nothing is imputed. The derived
indicators ``u74``/``u75`` (no earnings in 1974/1975) are used by Dehejia & Wahba (2002).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from causal_lab.data.schema import VARIABLES

CovType = Literal["HC3", "HC1", "nonrobust"]
TREAT = "treat"
INTERCEPT = "const"

# Derived 0/1 indicators: name -> (source earnings variable, label).
DERIVED: dict[str, tuple[str, str]] = {"u74": ("re74", "No earnings 1974"), "u75": ("re75", "No earnings 1975")}
REGRESSION_COVARIATES: tuple[str, ...] = ("age", "educ", "black", "hisp", "married", "nodegree", "re74", "re75",
                                          "u74", "u75")
SQUARABLE: tuple[str, ...] = ("age", "educ", "re74", "re75")  # continuous only: a 0/1 variable squared is itself
COV_TYPE_LABELS: dict[str, str] = {"HC3": "HC3 robust", "HC1": "HC1 robust", "nonrobust": "classical (homoskedastic)"}


def covariate_label(name: str) -> str:
    if name in DERIVED:
        return DERIVED[name][1]
    return VARIABLES[name].label if name in VARIABLES else name


def source_column(name: str) -> str:
    """The raw column a covariate is built from (``u74`` -> ``re74``)."""
    return DERIVED[name][0] if name in DERIVED else name


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``df`` with ``u74``/``u75`` added; missing where the source earnings are missing."""
    out = df.copy()
    for name, (src, _) in DERIVED.items():
        if src in out.columns:
            x = pd.to_numeric(out[src], errors="coerce").astype("float64")
            out[name] = np.where(x.isna(), np.nan, (x == 0).astype("float64"))
    return out


# ------------------------------------------------------------------------------------------- model specification
@dataclass(frozen=True)
class ModelSpec:
    """Covariates plus optional squared terms and treatment-covariate interactions."""

    covariates: tuple[str, ...]
    squared: tuple[str, ...] = ()
    interactions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        unknown = [c for c in self.covariates if c not in REGRESSION_COVARIATES]
        if unknown:
            raise ValueError(f"Unknown covariate(s): {', '.join(unknown)}.")
        for name, terms in (("covariates", self.covariates), ("squared", self.squared),
                            ("interactions", self.interactions)):
            if len(set(terms)) != len(terms):
                raise ValueError(f"Duplicate entries in {name}.")
        bad_sq = [c for c in self.squared if c not in self.covariates or c not in SQUARABLE]
        if bad_sq:
            raise ValueError(f"Squared terms must be selected continuous covariates: {', '.join(bad_sq)}.")
        bad_int = [c for c in self.interactions if c not in self.covariates]
        if bad_int:
            raise ValueError(f"Interactions must use selected covariates: {', '.join(bad_int)}.")

    @property
    def columns_needed(self) -> tuple[str, ...]:
        """Raw data columns the model reads (derived indicators map to their earnings variable)."""
        return tuple(dict.fromkeys(source_column(c) for c in self.covariates))

    def terms(self, include_treat: bool) -> list[str]:
        out = [TREAT] if include_treat else []
        out += list(self.covariates) + [f"{c}^2" for c in self.squared]
        if include_treat:
            out += [f"{TREAT}:{c}" for c in self.interactions]
        return out

    def formula(self, outcome: str = "re78", include_treat: bool = True, per_line: int = 4) -> str:
        """LaTeX preview of the fitted equation, broken into lines of ``per_line`` terms."""
        parts = [r"\beta_0"] + ([r"\tau\,T"] if include_treat else [])
        k = 0
        for c in self.covariates:
            k += 1
            parts.append(rf"\beta_{{{k}}}\,\text{{{c}}}")
        for c in self.squared:
            k += 1
            parts.append(rf"\beta_{{{k}}}\,\text{{{c}}}^2")
        if include_treat:
            parts += [rf"\gamma_{{{j}}}\,T\cdot\text{{{c}}}" for j, c in enumerate(self.interactions, start=1)]
            parts.append(r"\varepsilon")
            lhs = rf"\text{{{outcome}}}"
        else:
            lhs = rf"\widehat m_0(X)"
        lines = [" + ".join(parts[i:i + per_line]) for i in range(0, len(parts), per_line)]
        return r"\begin{aligned} " + lhs + " &= " + " \\\\ &\\quad + ".join(lines) + r" \end{aligned}"


# Model presets that reproduce published specifications (see ``data.published.PUBLISHED_REGRESSION``).
PRESETS: dict[str, tuple[str, ModelSpec]] = {
    "lalonde": ("LaLonde 1986 (Table 5, col. 5)",
                ModelSpec(("age", "educ", "nodegree", "black", "hisp"), squared=("age",))),
    "dw": ("Dehejia & Wahba 2002 (all covariates)",
           ModelSpec(("age", "educ", "black", "hisp", "married", "nodegree", "re74", "re75", "u74", "u75"))),
}


def term_label(term: str) -> str:
    if term == INTERCEPT:
        return "Intercept"
    if term == TREAT:
        return "Treatment (T)"
    if term.startswith(f"{TREAT}:"):
        return f"T × {covariate_label(term.split(':', 1)[1])}"
    if term.endswith("^2"):
        return f"{covariate_label(term[:-2])}²"
    return covariate_label(term)


def design_matrix(df: pd.DataFrame, spec: ModelSpec, treat: np.ndarray | None = None) -> pd.DataFrame:
    """Intercept, [T], covariates, squares, [T x covariate]. ``df`` must already contain derived columns."""
    X = pd.DataFrame(index=df.index)
    X[INTERCEPT] = 1.0
    if treat is not None:
        X[TREAT] = np.asarray(treat, dtype="float64")
    for c in spec.covariates:
        X[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    for c in spec.squared:
        X[f"{c}^2"] = X[c] ** 2
    if treat is not None:
        for c in spec.interactions:
            X[f"{TREAT}:{c}"] = X[TREAT] * X[c]
    return X


def _check_identified(X: pd.DataFrame, where: str) -> None:
    """Raise a readable error if a column is constant or the design is rank deficient."""
    const = [term_label(c) for c in X.columns if c != INTERCEPT and np.nanstd(X[c].to_numpy()) == 0]
    if const:
        raise ValueError(f"No variation in {', '.join(const)} among the {where}, so the model cannot estimate "
                         "its coefficient. Remove it from the model.")
    if np.linalg.matrix_rank(X.to_numpy()) < X.shape[1]:
        raise ValueError(f"The selected terms are perfectly collinear among the {where} (one is an exact "
                         "combination of others). Remove a term.")


# ---------------------------------------------------------------------------------------------- estimation sample
@dataclass(frozen=True)
class SampleInfo:
    """Rows used and rows dropped for missing values, per group label."""

    used: Mapping[str, int]
    excluded: Mapping[str, int]
    missing_by_variable: Mapping[str, int]

    @property
    def n(self) -> int:
        return int(sum(self.used.values()))

    @property
    def n_excluded(self) -> int:
        return int(sum(self.excluded.values()))


def unavailable_covariates(df: pd.DataFrame, group_ids: Sequence[str], group_col: str = "series") -> list[str]:
    """Covariates with no recorded value in at least one of the groups (e.g. ``re74`` in the original NSW file)."""
    out = []
    for c in REGRESSION_COVARIATES:
        src = source_column(c)
        if src not in df.columns:
            out.append(c)
            continue
        for gid in group_ids:
            if not df.loc[df[group_col] == gid, src].notna().any():
                out.append(c)
                break
    return out


def estimation_sample(df: pd.DataFrame, groups: Mapping[str, str], spec: ModelSpec, outcome: str,
                      group_col: str = "series") -> tuple[pd.DataFrame, SampleInfo]:
    """Rows of the given groups only, complete on outcome and model columns (listwise deletion, reported).

    ``groups`` maps group id -> label. Raises ``ValueError`` if a covariate is not recorded at all in a group:
    that is a missing variable, not missing data, and dropping the whole group would change the design.
    """
    missing_var = unavailable_covariates(df, list(groups), group_col)
    bad = [c for c in spec.covariates if c in missing_var]
    if bad:
        names = ", ".join(f"{covariate_label(c)} ({c})" for c in bad)
        verb = "is" if len(bad) == 1 else "are"
        raise ValueError(f"{names} {verb} not recorded for every group in this comparison, so cannot be used. "
                         "Nothing is imputed.")
    sub = add_derived(df.loc[df[group_col].isin(list(groups))])
    cols = [outcome, *spec.covariates]
    complete = sub[cols].notna().all(axis=1)
    used = {groups[g]: int((complete & (sub[group_col] == g)).sum()) for g in groups}
    excluded = {groups[g]: int((~complete & (sub[group_col] == g)).sum()) for g in groups}
    missing = {c: int(sub[c].isna().sum()) for c in cols if sub[c].isna().any()}
    return sub.loc[complete], SampleInfo(used, excluded, missing)


# --------------------------------------------------------------------------------------------------- results
@dataclass(frozen=True)
class Effect:
    """A point estimate with SE and CI (``p_value`` is NaN when not computed)."""

    label: str
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float = float("nan")


def _coef_table(res, conf_level: float) -> pd.DataFrame:
    ci = np.asarray(res.conf_int(alpha=1 - conf_level))
    return pd.DataFrame({
        "term": [term_label(t) for t in res.params.index],
        "coef": res.params.to_numpy(), "se": res.bse.to_numpy(), "t": res.tvalues.to_numpy(),
        "p_value": res.pvalues.to_numpy(), "ci_low": ci[:, 0], "ci_high": ci[:, 1],
    })


def _fit(y: np.ndarray, X: pd.DataFrame, cov_type: CovType):
    model = sm.OLS(y, X)
    return model.fit() if cov_type == "nonrobust" else model.fit(cov_type=cov_type, use_t=True)


@dataclass(frozen=True)
class PooledOLSResult:
    spec: ModelSpec
    cov_type: CovType
    conf_level: float
    outcome: str
    sample: SampleInfo
    coefficients: pd.DataFrame
    treat_coef: Effect
    # Interaction models only: tau + g' mean_T(X), standardized over the treated in the estimation sample.
    average_effect: Effect | None
    r2: float
    adj_r2: float
    resid_se: float
    df_resid: float
    fitted: np.ndarray = field(repr=False)
    residuals: np.ndarray = field(repr=False)
    treated: np.ndarray = field(repr=False)  # 1 = NSW treated, 0 = observational control, aligned with fitted

    @property
    def adjusted_effect(self) -> Effect:
        """The quantity to compare with the benchmark: the average effect if interacted, else the coefficient."""
        return self.average_effect or self.treat_coef

    @property
    def n_treated(self) -> int:
        return int(self.treated.sum())

    @property
    def n_control(self) -> int:
        return int(len(self.treated) - self.treated.sum())


TREAT_COEF_LABEL = "regression-adjusted treatment coefficient"
TREAT_COEF_AT_ZERO_LABEL = "treatment coefficient (effect at covariates = 0)"
AVERAGE_EFFECT_LABEL = "average adjusted effect over the treated (standardized)"
ATT_LABEL = "regression-based ATT estimate"


def pooled_ols(
    df: pd.DataFrame,
    *,
    treated: str,
    control: str,
    spec: ModelSpec,
    labels: Mapping[str, str] | None = None,
    outcome: str = "re78",
    cov_type: CovType = "HC3",
    conf_level: float = 0.95,
    group_col: str = "series",
) -> PooledOLSResult:
    """OLS of ``outcome`` on T and the specified terms, using only the ``treated`` and ``control`` groups.

    T is 1 for rows of the ``treated`` group and 0 for the ``control`` group, whatever other groups ``df`` holds
    (rows of any other group, such as a randomized control, are ignored).
    """
    if treated == control:
        raise ValueError("Treated and control must be different groups.")
    labels = labels or {}
    groups = {treated: labels.get(treated, treated), control: labels.get(control, control)}
    data, info = estimation_sample(df, groups, spec, outcome, group_col)
    t = (data[group_col] == treated).to_numpy(dtype="float64")
    if t.sum() < 2 or (1 - t).sum() < 2:
        raise ValueError("Each group needs at least 2 complete observations.")
    X = design_matrix(data, spec, treat=t)
    _check_identified(X, "treated and control observations")
    y = data[outcome].to_numpy(dtype="float64")
    res = _fit(y, X, cov_type)
    coefs = _coef_table(res, conf_level)
    i = list(X.columns).index(TREAT)
    tau_label = TREAT_COEF_AT_ZERO_LABEL if spec.interactions else TREAT_COEF_LABEL
    tau = Effect(tau_label, float(res.params.iloc[i]), float(res.bse.iloc[i]), float(coefs.ci_low[i]),
                 float(coefs.ci_high[i]), float(res.pvalues.iloc[i]))
    avg = None
    if spec.interactions:
        # Linear combination g'beta with g = 1 on T and mean_T(x) on T*x; Var = g' V g (V robust if chosen).
        g = np.zeros(X.shape[1])
        g[i] = 1.0
        means = data.loc[t == 1, list(spec.interactions)].astype("float64").mean()
        for c in spec.interactions:
            g[list(X.columns).index(f"{TREAT}:{c}")] = means[c]
        est = float(g @ res.params.to_numpy())
        se = float(np.sqrt(g @ np.asarray(res.cov_params()) @ g))
        crit = stats.t.ppf(0.5 + conf_level / 2, res.df_resid)
        p = float(2 * stats.t.sf(abs(est / se), res.df_resid)) if se > 0 else float("nan")
        avg = Effect(AVERAGE_EFFECT_LABEL, est, se, est - crit * se, est + crit * se, p)
    return PooledOLSResult(
        spec=spec, cov_type=cov_type, conf_level=conf_level, outcome=outcome, sample=info, coefficients=coefs,
        treat_coef=tau, average_effect=avg, r2=float(res.rsquared), adj_r2=float(res.rsquared_adj),
        resid_se=float(np.sqrt(res.scale)), df_resid=float(res.df_resid), fitted=np.asarray(res.fittedvalues),
        residuals=np.asarray(res.resid), treated=t,
    )


@dataclass(frozen=True)
class RegressionATTResult:
    spec: ModelSpec
    conf_level: float
    outcome: str
    sample: SampleInfo
    coefficients: pd.DataFrame  # control-only outcome model, HC3 SEs
    observed_mean: float        # mean Y of treated in the estimation sample
    predicted_mean: float       # mean m0_hat(X) for the same treated
    att: Effect                 # percentile-bootstrap CI; se = bootstrap SD
    n_boot: int
    n_boot_failed: int
    seed: int
    boot_estimates: np.ndarray = field(repr=False)
    r2: float = float("nan")                # control model fit, among controls
    adj_r2: float = float("nan")
    resid_se: float = float("nan")
    y_treated: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    m0_treated: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    control_fitted: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    control_residuals: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)

    @property
    def n_treated(self) -> int:
        return len(self.y_treated)

    @property
    def n_control(self) -> int:
        return len(self.control_residuals)

    @property
    def share_negative_predictions(self) -> float:
        """Share of treated with a predicted untreated earnings below $0 (impossible values: a model-form warning)."""
        return float((self.m0_treated < 0).mean()) if len(self.m0_treated) else float("nan")


def regression_att(
    df: pd.DataFrame,
    *,
    treated: str,
    control: str,
    spec: ModelSpec,
    labels: Mapping[str, str] | None = None,
    outcome: str = "re78",
    n_boot: int = 500,
    seed: int = 12345,
    conf_level: float = 0.95,
    group_col: str = "series",
) -> RegressionATTResult:
    """Fit m0 on the ``control`` group only, predict for the ``treated`` group, average Y - m0_hat.

    The treated outcomes never enter the fit. Bootstrap: resample treated and controls separately (with
    replacement, original group sizes), refit m0 on the resampled controls, recompute the ATT. Replications whose
    resampled design is rank deficient are skipped and counted in ``n_boot_failed``.
    """
    if spec.interactions:
        raise ValueError("The control-only model has no treatment term, so treatment interactions do not apply.")
    if treated == control:
        raise ValueError("Treated and control must be different groups.")
    if n_boot < 2:
        raise ValueError("n_boot must be at least 2.")
    labels = labels or {}
    groups = {treated: labels.get(treated, treated), control: labels.get(control, control)}
    data, info = estimation_sample(df, groups, spec, outcome, group_col)
    is_t = (data[group_col] == treated).to_numpy()
    ctrl, trt = data.loc[~is_t], data.loc[is_t]
    if len(trt) < 2 or len(ctrl) < 2:
        raise ValueError("Each group needs at least 2 complete observations.")
    Xc, Xt = design_matrix(ctrl, spec), design_matrix(trt, spec)
    _check_identified(Xc, "observational controls")
    yc, yt = ctrl[outcome].to_numpy("float64"), trt[outcome].to_numpy("float64")
    res = _fit(yc, Xc, "HC3")
    m0 = np.asarray(Xt.to_numpy() @ res.params.to_numpy())
    att = float(np.mean(yt - m0))

    rng = np.random.default_rng(seed)
    xc, xt = Xc.to_numpy(), Xt.to_numpy()
    k, nc, nt = xc.shape[1], len(yc), len(yt)
    boots, failed = [], 0
    for _ in range(n_boot):
        ic, it = rng.integers(0, nc, nc), rng.integers(0, nt, nt)
        beta, _, rank, _ = np.linalg.lstsq(xc[ic], yc[ic], rcond=None)
        if rank < k:
            failed += 1
            continue
        boots.append(float(np.mean(yt[it] - xt[it] @ beta)))
    b = np.asarray(boots)
    if len(b) < 2:
        raise ValueError("Too few bootstrap replications could be fitted; simplify the model.")
    alpha = 1 - conf_level
    lo, hi = np.quantile(b, [alpha / 2, 1 - alpha / 2])
    effect = Effect(ATT_LABEL, att, float(b.std(ddof=1)), float(lo), float(hi))
    return RegressionATTResult(
        spec=spec, conf_level=conf_level, outcome=outcome, sample=info, coefficients=_coef_table(res, conf_level),
        observed_mean=float(yt.mean()), predicted_mean=float(m0.mean()), att=effect, n_boot=n_boot,
        n_boot_failed=failed, seed=seed, boot_estimates=b, r2=float(res.rsquared), adj_r2=float(res.rsquared_adj),
        resid_se=float(np.sqrt(res.scale)), y_treated=yt, m0_treated=m0,
        control_fitted=np.asarray(res.fittedvalues), control_residuals=np.asarray(res.resid),
    )


# ----------------------------------------------------------------------------------------- overlap diagnostics
def covariate_ranges(df: pd.DataFrame, *, treated: str, control: str, covariates: Sequence[str],
                     labels: Mapping[str, str] | None = None, group_col: str = "series") -> pd.DataFrame:
    """Per covariate: each group's mean, min and max, and the share of treated outside the control range.

    "Outside the central control range" uses the controls' 1st-99th percentiles: treated people there are
    represented by very few controls, so their predictions lean on the model's functional form.
    """
    labels = labels or {}
    data = add_derived(df.loc[df[group_col].isin([treated, control])])
    rows = []
    for c in covariates:
        xt = pd.to_numeric(data.loc[data[group_col] == treated, c], errors="coerce").dropna().to_numpy("float64")
        xc = pd.to_numeric(data.loc[data[group_col] == control, c], errors="coerce").dropna().to_numpy("float64")
        if not len(xt) or not len(xc):
            continue
        p01, p99 = np.quantile(xc, [0.01, 0.99])
        rows.append({
            "variable": covariate_label(c),
            f"mean {labels.get(treated, 'treated')}": xt.mean(), f"mean {labels.get(control, 'control')}": xc.mean(),
            "treated min": xt.min(), "treated max": xt.max(), "control min": xc.min(), "control max": xc.max(),
            "treated outside control range": float(((xt < xc.min()) | (xt > xc.max())).mean()),
            "treated outside control 1–99%": float(((xt < p01) | (xt > p99)).mean()),
        })
    return pd.DataFrame(rows)


def extrapolation_share(x_control: np.ndarray, x_treated: np.ndarray, quantile: float = 0.99) -> float:
    """Share of treated whose Mahalanobis distance from the control mean exceeds the controls' ``quantile``.

    Measured on the model's covariate columns (no intercept). Treated far outside the bulk of the controls get
    predictions the controls barely inform: an extrapolation warning, not a formal test.
    """
    xc, xt = np.asarray(x_control, float), np.asarray(x_treated, float)
    if xc.ndim == 1:
        xc, xt = xc[:, None], xt[:, None]
    keep = xc.std(axis=0) > 0
    if not keep.any():
        return float("nan")
    xc, xt = xc[:, keep], xt[:, keep]
    mu, inv = xc.mean(axis=0), np.linalg.pinv(np.atleast_2d(np.cov(xc, rowvar=False)))
    d_c = np.einsum("ij,jk,ik->i", xc - mu, inv, xc - mu)
    d_t = np.einsum("ij,jk,ik->i", xt - mu, inv, xt - mu)
    return float((d_t > np.quantile(d_c, quantile)).mean())
