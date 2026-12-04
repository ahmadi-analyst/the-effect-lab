"""Regression lab (Phase 3): regression adjustment of NSW treated vs one CPS-SSA/PSID control group.

Layout: left column = sample selection (one NSW sample, one observational file); right panel = two tabs.
Tab A fits pooled OLS on treated + observational controls (LaLonde-style regression adjustment). Tab B fits an
outcome model on the observational controls only and predicts the treated's untreated earnings (regression ATT).
The randomized NSW control is never in a regression; it only gives the experimental benchmark.
"""

from typing import cast

import numpy as np
import pandas as pd
import streamlit as st

from causal_lab.analysis import regression as reg
from causal_lab.analysis.experimental import LABEL as BENCHMARK_LABEL
from causal_lab.analysis.observational import UNADJUSTED_LABEL, unadjusted_comparisons
from causal_lab.data import EXPERIMENTAL_SOURCES, OBSERVATIONAL_SOURCES, SOURCES, assemble, make_observational_design
from causal_lab.data.published import BENCHMARK, published_regression_for
from causal_lab.data.schema import OUTCOME
from causal_lab.ui import components as ui
from causal_lab.visualization import distributions as viz
from causal_lab.visualization.regression import EstimateRow, estimates_figure, residual_histogram, residual_vs_fitted
from causal_lab.visualization.theme import SeriesStyle

LEVEL, PCT = 0.95, "95%"
FORMS = {"linear": "Linear additive", "squared": "Squared terms", "interactions": "Treatment interactions"}
DEFAULT_COVARIATES = ("age", "educ", "black", "hisp", "married", "nodegree", "re74", "re75")
BOOT_REPS = [200, 500, 1000, 2000]
SE_OPTIONS = {"HC3": "HC3 (robust)", "HC1": "HC1 (robust)", "nonrobust": "Classical"}


def usd(x: float) -> str:
    return f"−${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def ci_text(lo: float, hi: float) -> str:
    return f"{PCT} CI {usd(lo)} to {usd(hi)}"


# ------------------------------------------------------------------ sample selection (left column)
# First visit: start from the samples chosen on the Observational comparison page or in the Phase 1 labs.
in_workspace = st.session_state.get(ui.WS_SOURCES, [])
prev_exp = st.session_state.get("obs_exp")
default_exp = prev_exp if prev_exp in EXPERIMENTAL_SOURCES else next(
    (k for k in in_workspace if k in EXPERIMENTAL_SOURCES), "nsw")
prev_obs = [k for k in OBSERVATIONAL_SOURCES if st.session_state.get(f"obs_ds_{k}")]
default_obs = (prev_obs or [k for k in in_workspace if k in OBSERVATIONAL_SOURCES] or ["cps"])[0]

left, main = st.columns(ui.LEFT_RATIO, gap="medium")
with left, st.container(border=True, height="stretch", gap="xsmall"):
    st.markdown("**Samples**")
    st.caption(":material/science: Experimental NSW sample")
    experimental = st.radio(
        "Experimental NSW sample", list(EXPERIMENTAL_SOURCES), index=list(EXPERIMENTAL_SOURCES).index(default_exp),
        format_func=lambda k: SOURCES[k].short, key="reg_exp", persist_state="session", label_visibility="collapsed",
        captions=["LaLonde 1986 · no re74", "Dehejia & Wahba"],
        help="Its treated group enters the regressions. Its own randomized control gives the benchmark only.")
    st.caption(":material/travel_explore: Observational control group")
    observational = st.radio(
        "Observational control group", list(OBSERVATIONAL_SOURCES),
        index=list(OBSERVATIONAL_SOURCES).index(default_obs), format_func=lambda k: SOURCES[k].short, key="reg_obs",
        persist_state="session", label_visibility="collapsed",
        captions=[f"{SOURCES[k].expected_counts[0]:,} men" for k in OBSERVATIONAL_SOURCES],
        help="One comparison file at a time. Files are never pooled with each other or with the randomized control.")
    st.caption(":material/block: Regressions use the NSW treated and this one file only. The randomized control "
               "never enters a regression.")

design = make_observational_design(experimental, [observational])
exp_src, obs_src = SOURCES[experimental], SOURCES[observational]
treated, control, obs = design.treated, design.benchmark_control, design.comparisons[0]
labels = {treated.id: f"{exp_src.short} treated", control.id: f"{exp_src.short} randomized control",
          obs.id: obs_src.short}
reg_labels = {treated.id: labels[treated.id], obs.id: labels[obs.id]}  # the two groups in every regression

with main:
    ui.page_header(
        "Regression lab",
        "Can adjusting for observed characteristics bring an observational estimate close to the experimental "
        "benchmark, and how much does the answer depend on the model?",
        ":material/show_chart:",
    )
    sources = {k: ui.load(k) for k in design.sources}
    specs = design.series()
    df = assemble(sources, specs)
    cache_key = ("regression", *(s.id for s in specs), *ui.data_stamps(design.sources))
    n_of = df["series"].value_counts().to_dict()
    n_t, n_o = n_of.get(treated.id, 0), n_of.get(obs.id, 0)

    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.badge(f"Treated: {labels[treated.id]} · n = {n_t:,}", color="blue", icon=":material/person:")
        st.badge(f"Observational controls: {labels[obs.id]} · n = {n_o:,}", color="orange",
                 icon=":material/travel_explore:")
        st.badge(f"Benchmark only: {labels[control.id]} · n = {n_of.get(control.id, 0):,}", color="green",
                 icon=":material/science:")

    @st.cache_data(show_spinner=False, max_entries=32)
    def compare(_df, key, names):
        # The Phase 2 calculation: experimental benchmark + unadjusted difference (Welch SE, t-based CI).
        return unadjusted_comparisons(_df, treated=treated.id, benchmark=control.id, comparisons={obs.id: names[obs.id]},
                                      labels=names, outcome=OUTCOME, conf_level=LEVEL)

    try:
        cmp = compare(df, cache_key, labels)
    except ValueError as exc:
        st.error(f"The experimental benchmark cannot be computed for {exp_src.short}: {exc}", icon=":material/error:")
        st.stop()
    bench = cmp.benchmark.result
    unadj = cmp.observational[0].result if cmp.observational else None

    unavailable = reg.unavailable_covariates(df, [treated.id, obs.id])
    available = [c for c in reg.REGRESSION_COVARIATES if c not in unavailable]
    pal = ui.pal()

    def bench_row() -> EstimateRow:
        return EstimateRow(f"Experimental benchmark ({exp_src.short})", "experimental", BENCHMARK_LABEL,
                           bench.estimate, bench.ci_low, bench.ci_high, bench.se,
                           f"{labels[treated.id]} (N = {bench.treated.n:,}) − {labels[control.id]} "
                           f"(N = {bench.control.n:,})<br>Welch SE")

    def unadj_row() -> EstimateRow | None:
        if unadj is None:
            return None
        return EstimateRow(f"Unadjusted difference vs {obs_src.short}", "unadjusted", UNADJUSTED_LABEL,
                           unadj.estimate, unadj.ci_low, unadj.ci_high, unadj.se,
                           f"{labels[treated.id]} (N = {unadj.treated.n:,}) − {obs_src.short} "
                           f"(N = {unadj.control.n:,})<br>Welch SE")

    # ------------------------------------------------------------------ shared model controls
    def model_controls(prefix: str, allow_interactions: bool) -> reg.ModelSpec:
        """Covariates, model form and its terms. Options are only covariates recorded in both groups."""
        ck, fk = f"{prefix}_cov_{experimental}", f"{prefix}_form"
        sk, ik = f"{prefix}_sq_{experimental}", f"{prefix}_int_{experimental}"
        squarable = [c for c in reg.SQUARABLE if c in available]
        forms = [f for f in FORMS if allow_interactions or f != "interactions"]
        st.session_state.setdefault(ck, [c for c in DEFAULT_COVARIATES if c in available])
        st.session_state.setdefault(fk, "linear")
        st.session_state.setdefault(sk, [c for c in ("age",) if c in squarable])
        st.session_state.setdefault(ik, [c for c in ("re75",) if c in available])

        def apply(preset: str) -> None:
            spec = reg.PRESETS[preset][1]
            st.session_state[ck] = [c for c in spec.covariates if c in available]
            st.session_state[fk] = "squared" if spec.squared else "linear"
            st.session_state[sk] = list(spec.squared)

        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.caption(":material/menu_book: Published specifications:", width="content")
            for key, (name, spec) in reg.PRESETS.items():
                missing = [c for c in spec.covariates if c not in available]
                st.button(name, key=f"{prefix}_preset_{key}", on_click=apply, args=(key,), disabled=bool(missing),
                          help=(f"Needs {', '.join(missing)}, which {exp_src.short} does not record." if missing
                                else "Sets the covariates and model form; you can change them afterwards."))
        covs = st.pills("Pre-treatment covariates", available, selection_mode="multi", format_func=reg.covariate_label,
                        key=ck, persist_state="session",
                        help="Measured before NSW. 1978 earnings are the outcome and are never a covariate. "
                             "'No earnings 1974/1975' are 0/1 indicators derived from re74/re75 (used by D&W).")
        if unavailable:
            st.caption(f":material/block: Not offered: {', '.join(reg.covariate_label(c) for c in unavailable)}. "
                       f"The {exp_src.short} file does not record 1974 earnings, and nothing is imputed. "
                       "Select D&W to use them.")
        form = st.segmented_control("Model form", forms, format_func=lambda f: FORMS[f], key=fk, required=True,
                                    persist_state="session")
        squared: tuple[str, ...] = ()
        interactions: tuple[str, ...] = ()
        if form == "squared":
            picked = st.pills("Squared terms", squarable, selection_mode="multi", key=sk, persist_state="session",
                              format_func=lambda c: f"{reg.covariate_label(c)}²",
                              help="Lets the effect of a continuous covariate curve. 0/1 variables are not offered: "
                                   "squaring them changes nothing.")
            squared = tuple(c for c in picked if c in covs)
            if len(squared) < len(picked):
                st.caption(":material/info: Left out because the covariate itself is not selected: "
                           + ", ".join(f"{reg.covariate_label(c)}²" for c in picked if c not in covs))
        elif form == "interactions":
            picked = st.pills("Interact with treatment (T × covariate)", available, selection_mode="multi", key=ik,
                              persist_state="session", format_func=reg.covariate_label,
                              help="Lets the treatment-control difference vary with the covariate.")
            interactions = tuple(c for c in picked if c in covs)
            if len(interactions) < len(picked):
                st.caption(":material/info: Left out because the covariate itself is not selected: "
                           + ", ".join(reg.covariate_label(c) for c in picked if c not in covs))
        return reg.ModelSpec(tuple(c for c in available if c in covs), squared, interactions)

    def exclusions_note(info: reg.SampleInfo) -> None:
        if info.n_excluded:
            parts = ", ".join(f"{g}: {n:,}" for g, n in info.excluded.items() if n)
            vars_ = ", ".join(f"{reg.covariate_label(v)} ({n:,})" for v, n in info.missing_by_variable.items())
            st.warning(f"**{info.n_excluded:,} observations excluded for missing values** ({parts}). Missing per "
                       f"variable: {vars_}. Nothing is imputed.", icon=":material/filter_alt:")
        else:
            st.caption(f":material/check: All observations used: "
                       f"{', '.join(f'{g} {n:,}' for g, n in info.used.items())}. No missing values in the model "
                       "variables.")

    def coefficient_table(coefs: pd.DataFrame, alt: str) -> None:
        coefs = coefs.round({"coef": 2, "se": 2, "ci_low": 2, "ci_high": 2})
        st.dataframe(coefs, hide_index=True, alt=alt, column_config={
            "term": st.column_config.TextColumn("Variable", pinned=True),
            "coef": st.column_config.NumberColumn("Coefficient", format="localized"),
            "se": st.column_config.NumberColumn("SE", format="localized"),
            "t": st.column_config.NumberColumn("t", format="%.2f"),
            "p_value": st.column_config.NumberColumn("p-value", format="%.4f"),
            "ci_low": st.column_config.NumberColumn(f"{PCT} CI low", format="localized"),
            "ci_high": st.column_config.NumberColumn(f"{PCT} CI high", format="localized"),
        })

    def overlap_section(spec: reg.ModelSpec, key: str) -> None:
        """Covariate ranges and a multivariate extrapolation check: treated vs the observational controls."""
        if not spec.covariates:
            st.caption("No covariates in the model, so there is nothing to extrapolate over.")
            return
        ranges = reg.covariate_ranges(df, treated=treated.id, control=obs.id, covariates=spec.covariates,
                                      labels=reg_labels)
        data = reg.add_derived(df)
        cols = list(spec.covariates)
        xc = data.loc[data["series"] == obs.id, cols].dropna().to_numpy("float64")
        xt = data.loc[data["series"] == treated.id, cols].dropna().to_numpy("float64")
        share = reg.extrapolation_share(xc, xt)
        outside = ranges.loc[ranges["treated outside control 1–99%"] > 0.05, "variable"].tolist()
        if share > 0.05 or outside:
            st.warning(
                f"**Limited overlap.** {share:.0%} of {labels[treated.id]} are farther from the {obs_src.short} "
                f"centre (Mahalanobis distance) than 99% of {obs_src.short} people"
                + (f"; more than 5% of treated lie outside the controls' 1st–99th percentile on {', '.join(outside)}"
                   if outside else "")
                + ". Their predictions depend on how the model extends beyond the control data.",
                icon=":material/warning:")
        else:
            st.caption(f":material/check: {share:.0%} of {labels[treated.id]} are farther from the {obs_src.short} "
                       f"centre than 99% of {obs_src.short} people (Mahalanobis distance on the model covariates).")
        pct_cols = ["treated outside control range", "treated outside control 1–99%"]
        st.dataframe(ranges, hide_index=True, key=f"{key}_ranges", alt="Covariate ranges by group",
                     column_config={c: st.column_config.NumberColumn(format="localized")
                                    for c in ranges.columns if c not in ("variable", *pct_cols)}
                     | {c: st.column_config.NumberColumn(c, format="percent") for c in pct_cols})
        st.caption(":material/info: Both groups can span the same range and still overlap poorly: a range only shows "
                   "the extremes. Most CPS-SSA/PSID people earned far more before 1976 than any NSW applicant, so the "
                   "regression line is shaped mostly by people unlike the treated.")

    # ------------------------------------------------------------------ cached estimation
    @st.cache_data(show_spinner=False, max_entries=64)
    def fit_pooled(_df, key, spec: reg.ModelSpec, cov_type: reg.CovType, names: dict) -> reg.PooledOLSResult:
        return reg.pooled_ols(_df, treated=treated.id, control=obs.id, spec=spec, labels=names, outcome=OUTCOME,
                              cov_type=cov_type, conf_level=LEVEL)

    @st.cache_data(show_spinner="Fitting and bootstrapping…", max_entries=32)
    def fit_att(_df, key, spec: reg.ModelSpec, n_boot: int, seed: int, names: dict) -> reg.RegressionATTResult:
        return reg.regression_att(_df, treated=treated.id, control=obs.id, spec=spec, labels=names, outcome=OUTCOME,
                                  n_boot=n_boot, seed=seed, conf_level=LEVEL)

    @st.cache_data(show_spinner=False, max_entries=8)
    def published_check(exp: str, stamps: tuple) -> list[dict]:
        rows = []
        for pub in published_regression_for(exp):
            ctrl_key = exp if pub.comparison == BENCHMARK else pub.comparison
            d = make_observational_design(exp, [] if pub.comparison == BENCHMARK else [pub.comparison])
            data = assemble({k: ui.load(k) for k in d.sources}, d.series())
            control_id = f"{ctrl_key}:0"
            spec = reg.PRESETS[pub.preset][1]
            fits = {ct: reg.pooled_ols(data, treated=f"{exp}:1", control=control_id, spec=spec, outcome=OUTCOME,
                                       cov_type=ct) for ct in ("nonrobust", "HC3")}
            est = fits["nonrobust"].treat_coef
            rows.append({"comparison": f"{SOURCES[exp].short} randomized control" if pub.comparison == BENCHMARK
                         else SOURCES[pub.comparison].short, "model": reg.PRESETS[pub.preset][0],
                         "published": pub.estimate, "published SE": pub.se, "this app": est.estimate,
                         "classical SE": est.se, "HC3 SE": fits["HC3"].treat_coef.se,
                         "app − published": est.estimate - pub.estimate, "source": pub.citation, "note": pub.note})
        return rows

    # ------------------------------------------------------------------ tab A: pooled OLS
    def pooled_math() -> None:
        st.latex(r"Y_i=\beta_0+\tau T_i+\boldsymbol{\beta}^{\top}X_i+\epsilon_i")
        st.markdown(
            r"""
* $Y_i$: earnings in 1978.  $T_i$: treatment indicator (1 = NSW treated, 0 = observational control).
* $X_i$: the selected pre-treatment covariates (plus squared terms if chosen).
* $\tau$: the regression-adjusted treatment coefficient, estimated by OLS on the treated and the observational
  controls only.

$\hat\tau$ **is not automatically causal.** It equals the effect of training only if, after conditioning on $X$,
treatment is unrelated to untreated earnings (*no unobserved confounding*) and the linear model is correctly
specified, including over the covariate values where the two groups barely overlap.

**With treatment interactions** $\gamma^{\top}(T_i X_i)$ the effect varies with $X$, and $\tau$ is the effect at
$X = 0$ (for example age 0 and no schooling), which nobody in the data has. The page therefore also reports the
effect averaged over the treated, a standardized (marginal) effect:
""")
        st.latex(r"\widehat{\tau}_{\text{avg}} = \hat\tau + \hat\gamma^{\top}\,\overline{X}_{T}"
                 r"\qquad \operatorname{SE} = \sqrt{g^{\top}\widehat V g},\; g = (\dots, 1, \overline{X}_T, \dots)")
        st.markdown(
            r"""
**Standard errors:** HC3 heteroskedasticity-robust by default, $\widehat V = (X^{\top}X)^{-1}X^{\top}
\operatorname{diag}\!\big(\hat e_i^2/(1-h_{ii})^2\big)X(X^{\top}X)^{-1}$; CIs and p-values use $t$ with $n-k$ degrees
of freedom. Earnings variance differs enormously between NSW and survey samples, so classical SEs are not reliable here.
""")

    @st.fragment
    def pooled_tab() -> None:
        ui.method_explainer(
            "Can we estimate the effect of job training more accurately by adjusting for differences in "
            "participants' characteristics?",
            f"One regression model is fitted using **{labels[treated.id]}** (n = {n_t:,}) and **{obs_src.short}** "
            f"controls (n = {n_o:,}). The randomized {exp_src.short} controls are excluded from regression fitting.",
            "The coefficient of the treatment indicator measures the regression-adjusted difference in 1978 earnings "
            "between the two groups.",
            pooled_math,
        )
        st.markdown("##### Model specification")
        with st.container(border=True):
            spec = model_controls("reg_a", allow_interactions=True)
            cov_type = st.segmented_control(
                "Standard errors", ["HC3", "HC1", "nonrobust"], key="reg_a_se", required=True, default="HC3",
                persist_state="session", format_func=lambda c: SE_OPTIONS[c],
                help="HC3 is robust to unequal error variances and recommended here. Classical SEs reproduce "
                     "LaLonde's published standard errors.")
        st.latex(spec.formula(OUTCOME))
        try:
            res = fit_pooled(df, cache_key, spec, cast(reg.CovType, cov_type), reg_labels)
        except ValueError as exc:
            st.error(str(exc), icon=":material/error:")
            return
        exclusions_note(res.sample)

        adj = res.adjusted_effect
        st.markdown("##### Treatment-effect comparison")
        m = st.grid(2, gap="small")
        m.metric("Experimental benchmark", usd(bench.estimate), border=True,
                 help=f"{BENCHMARK_LABEL}: {labels[treated.id]} − {labels[control.id]}. "
                      f"{ci_text(bench.ci_low, bench.ci_high)} (Welch).")
        if unadj is not None:
            m.metric(f"Unadjusted vs {obs_src.short}", usd(unadj.estimate),
                     f"{usd(unadj.estimate - bench.estimate)} vs benchmark", delta_color="off", delta_arrow="off",
                     border=True, help=f"{UNADJUSTED_LABEL}. {ci_text(unadj.ci_low, unadj.ci_high)} (Welch).")
        m.metric("Average adjusted effect (treated)" if spec.interactions else "Regression-adjusted coefficient",
                 usd(adj.estimate), f"{usd(adj.estimate - bench.estimate)} vs benchmark", delta_color="off",
                 delta_arrow="off", border=True,
                 help=f"{adj.label}. {ci_text(adj.ci_low, adj.ci_high)} ({reg.COV_TYPE_LABELS[cov_type]} SE), "
                      f"p = {adj.p_value:.3f}. The second line is the gap to the benchmark (benchmark discrepancy).")
        m.metric("Model fit", f"R² = {res.r2:.3f}", f"adj. R² {res.adj_r2:.3f} · N = {res.sample.n:,}",
                 delta_color="off", delta_arrow="off", border=True,
                 help="Share of 1978-earnings variance explained in the pooled sample. A high R² says nothing about "
                      "whether the treatment coefficient is causal.")

        detail = (f"N = {res.n_treated:,} treated + {res.n_control:,} {obs_src.short}"
                  f"<br>{reg.COV_TYPE_LABELS[cov_type]} SE")
        rows = [bench_row(), unadj_row()]
        if spec.interactions:
            rows.append(EstimateRow("Regression: average effect over treated", "adjusted", reg.AVERAGE_EFFECT_LABEL,
                                    adj.estimate, adj.ci_low, adj.ci_high, adj.se, detail))
        tau = res.treat_coef
        rows.append(EstimateRow("Regression: T coefficient at X = 0" if spec.interactions else
                                "Regression-adjusted T coefficient", "adjusted", tau.label, tau.estimate, tau.ci_low,
                                tau.ci_high, tau.se, detail))
        rows = [r for r in rows if r is not None]
        ui.show_plot(estimates_figure(rows, pal, x_title=f"Estimated difference in mean 1978 earnings "
                                                         f"(1982 USD), {PCT} CI"),
                     key="reg_a_fig", alt="Experimental benchmark, unadjusted and regression-adjusted estimates")
        gap_unadj = abs(unadj.estimate - bench.estimate) if unadj is not None else float("nan")
        gap_adj = abs(adj.estimate - bench.estimate)
        st.caption(
            f":material/info: The blue diamond is the **experimental benchmark** from the randomized "
            f"{exp_src.short} control. The orange dot replaces that control with {obs_src.short} survey respondents, "
            f"unadjusted (an association). The green square{'s are' if spec.interactions else ' is'} the "
            f"**regression-adjusted** observational estimate: still an association unless the model removes all "
            f"confounding. Adjustment moved the gap to the benchmark from {usd(gap_unadj)} to {usd(gap_adj)}; the "
            f"{PCT} CI of the adjusted estimate "
            f"{'contains' if adj.ci_low <= bench.estimate <= adj.ci_high else 'excludes'} the benchmark point "
            "estimate. Getting close to the benchmark here does not prove that the model is right in general."
            + (" With interactions the T coefficient is the effect at covariates = 0, a value nobody has, so compare "
               "the average effect instead." if spec.interactions else ""))

        st.markdown("##### Regression coefficients")
        st.caption(f"OLS on {labels[treated.id]} + {obs_src.short}; {reg.COV_TYPE_LABELS[cov_type]} standard errors, "
                   f"t-based {PCT} CIs. Coefficients other than T describe associations in the pooled sample.")
        coefficient_table(res.coefficients, "Pooled OLS coefficients")

        with st.expander("Model diagnostics", icon=":material/monitor_heart:"):
            st.markdown(f"**N used:** {res.n_treated:,} treated + {res.n_control:,} {obs_src.short} = {res.sample.n:,} · "
                        f"**excluded for missing values:** {res.sample.n_excluded:,} · **R²** {res.r2:.3f} · "
                        f"**adj. R²** {res.adj_r2:.3f} · **residual SE** {usd(res.resid_se)} · "
                        f"**residual df** {res.df_resid:,.0f}")
            t_style = SeriesStyle("t", labels[treated.id], pal.treated)
            c_style = SeriesStyle("c", obs_src.short, pal.control, dashed=True)
            is_t = res.treated == 1
            a, b = st.columns(2, gap="medium")
            with a:
                ui.show_plot(residual_histogram([(t_style, res.residuals[is_t]), (c_style, res.residuals[~is_t])], pal),
                             key="reg_a_resid_hist", alt="Residual distribution by group")
            with b:
                ui.show_plot(residual_vs_fitted([(t_style, res.fitted[is_t], res.residuals[is_t]),
                                                 (c_style, res.fitted[~is_t], res.residuals[~is_t])], pal),
                             key="reg_a_resid_fit", alt="Residuals against fitted values")
            st.caption(":material/info: Earnings are skewed with many zeros, so residuals are not normal and their "
                       "spread grows with fitted earnings (hence robust SEs). Small residuals or a high R² describe "
                       "prediction, not causal validity. The treated are a small group: their residuals barely "
                       "influence the fitted line.")
        with st.expander("Covariate overlap and extrapolation", icon=":material/join_inner:"):
            overlap_section(spec, "reg_a")
        with st.expander("Check against published results", icon=":material/menu_book:"):
            st.caption("Pooled OLS with the published specification (preset buttons above) for every comparison "
                       f"group of {exp_src.short}, classical SEs as in the papers. The benchmark row is the same "
                       "regression on the experimental sample. The input data are never changed to match the papers.")
            rows_pub = published_check(experimental, ui.data_stamps(SOURCES))
            st.dataframe(rows_pub, hide_index=True, alt="Published versus reproduced regression estimates",
                         column_config={c: st.column_config.NumberColumn(format="%.0f") for c in
                                        ("published", "published SE", "this app", "classical SE", "HC3 SE",
                                         "app − published")})
            if experimental == "nsw":
                st.caption("LaLonde's column 5 is reproduced to the dollar for the randomized controls, PSID-1/2/3 "
                           "and CPS-SSA-1 (SEs match except CPS-SSA-1: 577 vs 557). CPS-SSA-2/3 differ because the "
                           "NBER files are close to, not identical with, LaLonde's subsets.")
            else:
                st.caption("Dehejia & Wahba's regression estimates are reproduced (benchmark 1,671 vs 1,672) only when "
                           "the 'No earnings 1974/1975' indicators are included. Their SEs are bootstrapped (500 "
                           "replications), yet the classical SEs here match them within a few dollars.")

    # ------------------------------------------------------------------ tab B: regression-based ATT
    def att_math() -> None:
        st.markdown("First estimate untreated earnings from the observational controls only:")
        st.latex(r"\widehat m_0(X_i)=\widehat E[Y_i\mid T_i=0,X_i]")
        st.markdown("Then calculate:")
        st.latex(r"\widehat{ATT}_{reg}=\frac{1}{N_T}\sum_{i:T_i=1}\left[Y_i-\widehat m_0(X_i)\right]"
                 r"= \overline{Y}_T - \overline{\widehat m_0(X)}_T")
        st.markdown(
            r"""
This estimates the ATT only under three assumptions:

* **Conditional exchangeability:** given $X$, the treated's untreated earnings are distributed like the controls'
  earnings, $Y(0) \perp T \mid X$. No unobserved confounding.
* **Overlap:** the controls cover the covariate values of the treated; otherwise $\widehat m_0$ is extrapolated.
* **Correct model specification** of $m_0$ over the region where the treated are.

**CI:** percentile bootstrap. Each replication resamples the treated and the controls separately (with
replacement, original sizes), refits $\widehat m_0$ on the resampled controls and recomputes the ATT.

**Link with tab A:** a pooled regression with *every* covariate interacted with $T$, averaged over the treated, gives
exactly this ATT. A pooled model without interactions forces the controls' slopes onto the treated.
""")

    @st.fragment
    def att_tab() -> None:
        ui.method_explainer(
            "Can observational controls help us predict what NSW treated participants would have earned without "
            "receiving job training?",
            f"A regression model is fitted exclusively on the **{obs_src.short}** controls (n = {n_o:,}). That model "
            f"is then applied to the **{labels[treated.id]}** (n = {n_t:,}) to predict their untreated earnings. "
            f"The randomized {exp_src.short} controls are not used.",
            "The estimated ATT is the average difference between treated participants' actual earnings and their "
            "predicted earnings without treatment.",
            att_math,
        )
        st.markdown("##### Model specification")
        with st.container(border=True):
            spec = model_controls("reg_b", allow_interactions=False)
            row = st.container(horizontal=True, vertical_alignment="bottom", gap="medium")
            n_boot = row.segmented_control("Bootstrap replications", BOOT_REPS, default=500, key="reg_b_boot",
                                           required=True, persist_state="session",
                                           help="More replications give a more stable CI but take longer.")
            seed = row.number_input("Random seed", 0, 2**31 - 1, 12345, step=1, key="reg_b_seed", width=160,
                                    persist_state="session", help="Same seed, same bootstrap draws.")
            st.caption(":material/info: No treatment term and no treatment interactions: the model only learns how "
                       f"earnings relate to the covariates among {obs_src.short} people.")
        st.latex(spec.formula(OUTCOME, include_treat=False))
        try:
            res = fit_att(df, cache_key, spec, int(n_boot), int(seed), reg_labels)
        except ValueError as exc:
            st.error(str(exc), icon=":material/error:")
            return
        exclusions_note(res.sample)
        att = res.att

        st.markdown("##### Estimated ATT")
        m = st.grid(2, gap="small")
        m.metric(f"Observed mean, {labels[treated.id]}", usd(res.observed_mean), f"N = {res.n_treated:,}",
                 delta_color="off", delta_arrow="off", border=True,
                 help="Actual 1978 earnings of the treated in the estimation sample.")
        m.metric("Mean predicted untreated", usd(res.predicted_mean), f"model fitted on {res.n_control:,} "
                 f"{obs_src.short}", delta_color="off", delta_arrow="off", border=True,
                 help="Average of m0_hat(X) over the same treated people: a model-based counterfactual, not data.")
        m.metric("Regression-based ATT", usd(att.estimate), ci_text(att.ci_low, att.ci_high), delta_color="off",
                 delta_arrow="off", border=True,
                 help=f"Observed − predicted mean. Percentile bootstrap CI from {len(res.boot_estimates):,} "
                      f"replications (bootstrap SE {usd(att.se)}).")
        m.metric("Experimental benchmark", usd(bench.estimate), f"ATT − benchmark: {usd(att.estimate - bench.estimate)}",
                 delta_color="off", delta_arrow="off", border=True,
                 help=f"{BENCHMARK_LABEL} ({exp_src.short}). {ci_text(bench.ci_low, bench.ci_high)} (Welch).")
        if res.n_boot_failed:
            st.caption(f":material/warning: {res.n_boot_failed} of {res.n_boot} bootstrap replications were skipped: "
                       "a resample had no variation in a model term.")

        with st.container():
            st.markdown("**A · Observed vs predicted earnings**")
            plot = st.segmented_control("Plot", ["Histogram", "Density", "ECDF"], default="ECDF", key="reg_b_plot",
                                        required=True, persist_state="session")
            long = pd.DataFrame({"series": ["observed"] * res.n_treated + ["predicted"] * res.n_treated,
                                 OUTCOME: np.r_[res.y_treated, res.m0_treated]})
            styles = [SeriesStyle("observed", f"Observed (data), {labels[treated.id]}", pal.treated),
                      SeriesStyle("predicted", "Predicted untreated (model)", pal.adjusted, dashed=True)]
            title = "1978 earnings (1982 USD)"
            if plot == "Histogram":
                fig = viz.histogram_figure(long, OUTCOME, styles, pal, axis_title=title, bins=30, value_format=",.0f")
            elif plot == "Density":
                fig, _ = viz.density_figure(long, OUTCOME, styles, pal, axis_title=title)
            else:
                fig = viz.ecdf_figure(long, OUTCOME, styles, pal, axis_title=title, value_format=",.0f")
            ui.show_plot(fig, key="reg_b_dist", alt="Observed and predicted untreated 1978 earnings of the treated")
            neg = res.share_negative_predictions
            st.caption(
                ":material/info: Same treated people in both curves. Observed earnings are data; predicted untreated "
                "earnings are **model output**, never observed. Predictions are smooth averages, so they lack the "
                "many $0 values of real earnings." + (f" **{neg:.0%} of predictions are below $0**, impossible for "
                                                      "earnings: a sign of extrapolation or a poor model form."
                                                      if neg > 0 else ""))
        with st.container():
            st.markdown("**B · ATT comparison**")
            show_unadj = st.toggle("Show unadjusted difference", value=True, key="reg_b_unadj",
                                   disabled=unadj is None)
            rows = [bench_row(), unadj_row() if show_unadj else None,
                    EstimateRow("Regression-based ATT", "adjusted", reg.ATT_LABEL, att.estimate, att.ci_low,
                                att.ci_high, att.se,
                                f"Observed mean {usd(res.observed_mean)} − predicted {usd(res.predicted_mean)}"
                                f"<br>N = {res.n_treated:,} treated; model on {res.n_control:,} {obs_src.short}"
                                f"<br>Percentile bootstrap CI ({len(res.boot_estimates):,} replications)")]
            ui.show_plot(estimates_figure([r for r in rows if r is not None], pal,
                                          x_title=f"Estimated effect on 1978 earnings (1982 USD), {PCT} CI"),
                         key="reg_b_fig", alt="Regression-based ATT next to the experimental benchmark")
            st.caption(":material/info: The benchmark is the experimental difference in means for the whole "
                       f"{exp_src.short} sample; with randomization it also estimates the effect on the treated, so "
                       "the two are comparable. The bootstrap CI covers sampling error only, not model or "
                       "confounding error.")

        st.markdown("##### Outcome-model coefficients (controls only)")
        st.caption(f"OLS of 1978 earnings on the covariates among {obs_src.short} people; HC3 standard errors. These "
                   "describe earnings patterns in the survey sample, not effects of the covariates.")
        coefficient_table(res.coefficients, "Control-only outcome model coefficients")

        with st.expander("Model diagnostics", icon=":material/monitor_heart:"):
            st.markdown(f"**Control model:** N = {res.n_control:,} · **R²** {res.r2:.3f} · **adj. R²** "
                        f"{res.adj_r2:.3f} · **residual SE** {usd(res.resid_se)} · **treated predicted:** "
                        f"{res.n_treated:,} · **predictions below $0:** {res.share_negative_predictions:.1%} · "
                        f"**bootstrap:** {len(res.boot_estimates):,} of {res.n_boot:,} replications, seed {res.seed}")
            c_style = SeriesStyle("c", obs_src.short, pal.control, dashed=True)
            a, b = st.columns(2, gap="medium")
            with a:
                ui.show_plot(residual_histogram([(c_style, res.control_residuals)], pal), key="reg_b_resid_hist",
                             alt="Residual distribution of the control-only model")
            with b:
                ui.show_plot(residual_vs_fitted([(c_style, res.control_fitted, res.control_residuals)], pal),
                             key="reg_b_resid_fit", alt="Residuals against fitted values, controls")
            st.caption(":material/info: These residuals are for the controls the model was fitted on. How well it fits "
                       "them says nothing about how well it predicts the treated's untreated earnings, which are "
                       "never observed. A model can fit the controls well and still extrapolate badly.")
        with st.expander("Covariate overlap and extrapolation", icon=":material/join_inner:"):
            overlap_section(spec, "reg_b")

    # ------------------------------------------------------------------ tabs
    tab_a, tab_b = st.tabs(["A. Pooled OLS", "B. Regression-based ATT"], key="reg_tabs", on_change="rerun")
    if tab_a.open:
        with tab_a:
            pooled_tab()
    if tab_b.open:
        with tab_b:
            att_tab()

    ui.concept_section(
        r"""
Four different quantities appear on this page. They are not interchangeable:

| Quantity | Formula | Sample | What it is |
|---|---|---|---|
| Experimental difference in means | $\bar Y_T - \bar Y_C$ | NSW treated + randomized NSW control | credible effect estimate (benchmark) |
| Unadjusted observational difference | $\bar Y_T - \bar Y_O$ | NSW treated + CPS/PSID | association |
| Pooled regression coefficient $\hat\tau$ | OLS of $Y$ on $T$, $X$ | NSW treated + CPS/PSID | adjusted association; causal only under assumptions |
| Regression-based ATT | $\bar Y_T - \overline{\widehat m_0(X)}_T$ | $\widehat m_0$ fitted on CPS/PSID only | effect on the treated, under assumptions |

Without interactions, the pooled $\hat\tau$ is a variance-weighted average of covariate-specific differences, not
the ATT or the ATE of any particular population. With every covariate interacted with $T$ and averaged over the
treated, the pooled model gives exactly the regression ATT of tab B.
""",
        """
* **No unobserved confounding** (conditional exchangeability): given the selected covariates, NSW participation is
  unrelated to what people would have earned without training. Motivation, health, local labor markets and
  program-eligibility rules are not in the data.
* **Overlap:** the CPS/PSID controls must include people like the treated. Where they do not, estimates rely on the
  model's functional form (extrapolation).
* **Correct model specification:** the linear (or quadratic) form holds across the covariate range.
* **Comparable outcome:** 1978 earnings in 1982 dollars in every file. CPS-SSA earnings are capped at the Social
  Security taxable maximum, PSID earnings are not.
* **The benchmark** comes from the selected NSW sample's own randomized control (NSW and D&W give different
  benchmarks); it is never mixed into a regression.
""",
        """
* **Regression does not eliminate unobserved confounding.** It only compares people with the same values of the
  covariates in the model.
* **High R², small residuals or a good fit to the controls do not establish causal validity.** Prediction
  quality and absence of confounding are different properties.
* **Limited overlap makes estimates depend on extrapolation:** most full CPS-SSA/PSID respondents earned far more
  before 1976 than any NSW applicant, so the fitted relationship is driven by people unlike the treated.
* **Model dependence:** with the same data, different covariate sets and forms can move the estimate by thousands
  of dollars. LaLonde (1986) read this sensitivity as evidence against non-experimental methods; Dehejia & Wahba
  (1999, 2002) showed that with 1974 earnings and careful sample selection the estimates can come much closer.
* **Do not label every coefficient an ATE or ATT:** the pooled coefficient is an adjusted difference; only the
  interacted-and-averaged version and tab B target the effect on the treated.
""",
    )
