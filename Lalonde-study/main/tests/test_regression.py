"""Phase 3: pooled OLS, control-only regression ATT, diagnostics, published reproduction and the Regression lab page."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats
from streamlit.testing.v1 import AppTest

from causal_lab.analysis import regression as reg
from causal_lab.analysis.experimental import difference_in_means
from causal_lab.data import assemble, get_source, load_source, make_observational_design
from causal_lab.data.published import BENCHMARK, published_regression_for

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGE = "app_pages/regression.py"
T, C, O = "exp:1", "exp:0", "obs:0"  # treated, randomized control, observational control


# ---------------------------------------------------------------------------------------------------- fixtures
@pytest.fixture
def synth() -> pd.DataFrame:
    """Treated, randomized control and observational control with known structure."""
    rng = np.random.default_rng(0)

    def group(gid, n, treat, age_mu, effect):
        age = rng.normal(age_mu, 5, n)
        educ = rng.integers(6, 17, n).astype(float)
        black = rng.binomial(1, 0.5, n).astype(float)
        re75 = np.where(rng.random(n) < 0.4, 0.0, rng.gamma(2, 3000, n))
        re78 = 1000 + 50 * age + 300 * educ + 0.5 * re75 - 800 * black + effect + rng.normal(0, 3000, n)
        return pd.DataFrame({"series": gid, "treat": treat, "age": age, "educ": educ, "black": black,
                             "hisp": rng.binomial(1, 0.1, n).astype(float),
                             "married": rng.binomial(1, 0.3, n).astype(float),
                             "nodegree": rng.binomial(1, 0.6, n).astype(float), "re74": re75 * 0.9,
                             "re75": re75, "re78": re78})

    return pd.concat([group(T, 300, 1, 25, 1500), group(C, 400, 0, 25, 0), group(O, 1500, 0, 33, 0)],
                     ignore_index=True)


SPEC = reg.ModelSpec(("age", "educ", "black", "re75"))


def _real(data_dir, exp, obs=()):
    design = make_observational_design(exp, obs)
    return assemble({k: load_source(get_source(k), data_dir) for k in design.sources}, design.series())


# --------------------------------------------------------------------------------------------- model specification
def test_model_spec_validation_and_terms():
    spec = reg.ModelSpec(("age", "re75", "black"), squared=("age",), interactions=("re75",))
    assert spec.terms(include_treat=True) == ["treat", "age", "re75", "black", "age^2", "treat:re75"]
    assert spec.terms(include_treat=False) == ["age", "re75", "black", "age^2"]
    assert reg.ModelSpec(("u74", "age")).columns_needed == ("re74", "age")
    with pytest.raises(ValueError, match="Unknown"):
        reg.ModelSpec(("re78",))  # the outcome is never a covariate
    with pytest.raises(ValueError, match="Squared"):
        reg.ModelSpec(("age",), squared=("black",))
    with pytest.raises(ValueError, match="Squared"):
        reg.ModelSpec(("age",), squared=("educ",))  # base term not selected
    with pytest.raises(ValueError, match="Interactions"):
        reg.ModelSpec(("age",), interactions=("educ",))
    with pytest.raises(ValueError, match="Duplicate"):
        reg.ModelSpec(("age", "age"))
    f = spec.formula()
    assert r"\tau\,T" in f and r"\text{age}^2" in f and r"T\cdot\text{re75}" in f
    assert r"\tau" not in reg.ModelSpec(("age",)).formula(include_treat=False)


def test_derived_zero_earnings_indicators():
    df = pd.DataFrame({"re74": [0.0, 10.0, np.nan], "re75": [5.0, 0.0, 0.0]})
    out = reg.add_derived(df)
    assert out["u74"].tolist()[:2] == [1.0, 0.0] and np.isnan(out["u74"].iloc[2])
    assert out["u75"].tolist() == [0.0, 1.0, 1.0]


# ----------------------------------------------------------------------------------------------- tab A: pooled OLS
def test_pooled_ols_uses_only_treated_and_observational_rows(synth):
    res = reg.pooled_ols(synth, treated=T, control=O, spec=SPEC)
    assert res.sample.used == {T: 300, O: 1500} and res.n_treated == 300 and res.n_control == 1500
    # The randomized control is ignored: changing its outcomes changes nothing.
    shifted = synth.copy()
    shifted.loc[shifted.series == C, "re78"] += 1e6
    assert reg.pooled_ols(shifted, treated=T, control=O, spec=SPEC).treat_coef.estimate == pytest.approx(
        res.treat_coef.estimate, abs=1e-9)


def test_pooled_ols_matches_statsmodels_and_hc3_by_hand(synth):
    res = reg.pooled_ols(synth, treated=T, control=O, spec=SPEC)
    sub = synth[synth.series.isin([T, O])]
    X = sm.add_constant(pd.DataFrame({"treat": (sub.series == T).astype(float),
                                      **{c: sub[c] for c in SPEC.covariates}}))
    y = sub["re78"].to_numpy()
    ref = sm.OLS(y, X).fit()
    assert res.treat_coef.estimate == pytest.approx(ref.params["treat"])
    # HC3 sandwich computed by hand.
    Xm = X.to_numpy()
    bread = np.linalg.inv(Xm.T @ Xm)
    h = np.einsum("ij,jk,ik->i", Xm, bread, Xm)
    meat = Xm.T @ (Xm * (ref.resid.to_numpy() ** 2 / (1 - h) ** 2)[:, None])
    se = np.sqrt((bread @ meat @ bread)[1, 1])
    assert res.treat_coef.se == pytest.approx(se, rel=1e-8)
    crit = stats.t.ppf(0.975, len(y) - Xm.shape[1])
    assert res.treat_coef.ci_low == pytest.approx(res.treat_coef.estimate - crit * se, rel=1e-8)
    assert res.treat_coef.ci_high == pytest.approx(res.treat_coef.estimate + crit * se, rel=1e-8)
    assert res.r2 == pytest.approx(ref.rsquared) and res.adj_r2 == pytest.approx(ref.rsquared_adj)
    coefs = res.coefficients.set_index("term")
    assert coefs.loc["Treatment (T)", "coef"] == pytest.approx(ref.params["treat"])
    assert list(coefs.columns) == ["coef", "se", "t", "p_value", "ci_low", "ci_high"]
    classical = reg.pooled_ols(synth, treated=T, control=O, spec=SPEC, cov_type="nonrobust")
    assert classical.treat_coef.se == pytest.approx(ref.bse["treat"])


def test_no_covariates_gives_the_unadjusted_difference(synth):
    res = reg.pooled_ols(synth, treated=T, control=O, spec=reg.ModelSpec(()))
    dim = difference_in_means(synth.loc[synth.series == T, "re78"], synth.loc[synth.series == O, "re78"])
    assert res.treat_coef.estimate == pytest.approx(dim.estimate)


def test_interaction_model_reports_coefficient_at_zero_and_standardized_average(synth):
    spec = reg.ModelSpec(("age", "re75"), interactions=("age",))
    res = reg.pooled_ols(synth, treated=T, control=O, spec=spec)
    assert res.treat_coef.label == reg.TREAT_COEF_AT_ZERO_LABEL
    assert res.average_effect is not None and res.adjusted_effect is res.average_effect
    gamma = res.coefficients.set_index("term").loc["T × Age", "coef"]
    mean_age_t = synth.loc[synth.series == T, "age"].mean()
    assert res.average_effect.estimate == pytest.approx(res.treat_coef.estimate + gamma * mean_age_t)
    assert res.average_effect.ci_low < res.average_effect.estimate < res.average_effect.ci_high
    # Without interactions there is no separate average effect.
    plain = reg.pooled_ols(synth, treated=T, control=O, spec=reg.ModelSpec(("age", "re75")))
    assert plain.average_effect is None and plain.adjusted_effect is plain.treat_coef


def test_fully_interacted_average_equals_regression_att(synth):
    # Oaxaca-Blinder identity: every covariate interacted with T, averaged over the treated = control-only ATT.
    lin = reg.ModelSpec(("age", "educ", "re75"))
    full = reg.ModelSpec(lin.covariates, interactions=lin.covariates)
    pooled = reg.pooled_ols(synth, treated=T, control=O, spec=full)
    att = reg.regression_att(synth, treated=T, control=O, spec=lin, n_boot=20)
    assert pooled.average_effect is not None
    assert pooled.average_effect.estimate == pytest.approx(att.att.estimate, rel=1e-9)


# ---------------------------------------------------------------------------------------------- tab B: regression ATT
def test_control_only_model_never_sees_treated_outcomes(synth):
    res = reg.regression_att(synth, treated=T, control=O, spec=SPEC, n_boot=50)
    shifted = synth.copy()
    shifted.loc[shifted.series == T, "re78"] += 1000
    res2 = reg.regression_att(shifted, treated=T, control=O, spec=SPEC, n_boot=50)
    pd.testing.assert_frame_equal(res.coefficients, res2.coefficients)
    np.testing.assert_allclose(res.m0_treated, res2.m0_treated)
    assert res2.att.estimate == pytest.approx(res.att.estimate + 1000)
    assert "Treatment (T)" not in set(res.coefficients["term"])
    with pytest.raises(ValueError, match="interactions"):
        reg.regression_att(synth, treated=T, control=O, spec=reg.ModelSpec(("age",), interactions=("age",)))


def test_counterfactual_predictions_and_att(synth):
    res = reg.regression_att(synth, treated=T, control=O, spec=SPEC, n_boot=50)
    ctrl, trt = synth[synth.series == O], synth[synth.series == T]
    beta = sm.OLS(ctrl["re78"], sm.add_constant(ctrl[list(SPEC.covariates)])).fit().params.to_numpy()
    m0 = sm.add_constant(trt[list(SPEC.covariates)]).to_numpy() @ beta
    np.testing.assert_allclose(res.m0_treated, m0)
    assert res.predicted_mean == pytest.approx(m0.mean())
    assert res.observed_mean == pytest.approx(trt["re78"].mean())
    assert res.att.estimate == pytest.approx(np.mean(trt["re78"].to_numpy() - m0))
    assert res.att.estimate == pytest.approx(res.observed_mean - res.predicted_mean)
    assert res.n_treated == 300 and res.n_control == 1500
    # The synthetic data have a true effect of 1,500 and no confounding beyond the covariates.
    assert res.att.ci_low < 1500 < res.att.ci_high


def test_bootstrap_ci_is_reproducible_and_percentile_based(synth):
    a = reg.regression_att(synth, treated=T, control=O, spec=SPEC, n_boot=200, seed=7)
    b = reg.regression_att(synth, treated=T, control=O, spec=SPEC, n_boot=200, seed=7)
    c = reg.regression_att(synth, treated=T, control=O, spec=SPEC, n_boot=200, seed=8)
    np.testing.assert_array_equal(a.boot_estimates, b.boot_estimates)
    assert not np.array_equal(a.boot_estimates, c.boot_estimates)
    assert len(a.boot_estimates) == 200 and a.n_boot_failed == 0
    lo, hi = np.quantile(a.boot_estimates, [0.025, 0.975])
    assert (a.att.ci_low, a.att.ci_high) == (pytest.approx(lo), pytest.approx(hi))
    assert a.att.se == pytest.approx(a.boot_estimates.std(ddof=1))
    assert a.att.ci_low < a.att.estimate < a.att.ci_high


def test_bootstrap_resamples_groups_separately(synth, monkeypatch):
    calls = []
    make_rng = np.random.default_rng

    class Spy:
        def __init__(self, seed):
            self.rng = make_rng(seed)

        def integers(self, low, high, size):
            calls.append((high, size))
            return self.rng.integers(low, high, size)

    monkeypatch.setattr(np.random, "default_rng", Spy)
    reg.regression_att(synth, treated=T, control=O, spec=SPEC, n_boot=5)
    # Each replication draws n_c indices from the controls and n_t from the treated: sizes stay fixed.
    assert calls == [(1500, 1500), (300, 300)] * 5


# --------------------------------------------------------------------------------------------- missing values
def test_missing_values_are_excluded_and_reported(synth):
    df = synth.copy()
    t_rows = df.index[df.series == T][:7]
    o_rows = df.index[df.series == O][:11]
    df.loc[t_rows, "educ"] = np.nan
    df.loc[o_rows, "re75"] = np.nan
    res = reg.pooled_ols(df, treated=T, control=O, spec=SPEC, labels={T: "treated", O: "obs"})
    assert res.sample.excluded == {"treated": 7, "obs": 11} and res.sample.n == 300 + 1500 - 18
    assert res.sample.missing_by_variable == {"educ": 7, "re75": 11}
    att = reg.regression_att(df, treated=T, control=O, spec=SPEC, n_boot=20)
    # Observed and predicted means refer to the same 293 treated people.
    assert att.n_treated == 293 == len(att.m0_treated)
    assert att.observed_mean == pytest.approx(df.loc[df.series == T].drop(index=t_rows)["re78"].mean())
    # A variable that is missing in a model it does not enter excludes nobody.
    assert reg.pooled_ols(df, treated=T, control=O, spec=reg.ModelSpec(("age",))).sample.n_excluded == 0


def test_variable_missing_for_a_whole_group_is_refused(synth):
    df = synth.copy()
    df.loc[df.series == T, "re74"] = np.nan  # like the original NSW file
    assert set(reg.unavailable_covariates(df, [T, O])) == {"re74", "u74"}
    for fn in (reg.pooled_ols, reg.regression_att):
        with pytest.raises(ValueError, match="not recorded"):
            fn(df, treated=T, control=O, spec=reg.ModelSpec(("age", "re74")))


def test_constant_term_gives_a_readable_error(synth):
    df = synth.copy()
    df.loc[df.series == O, "hisp"] = 0.0
    with pytest.raises(ValueError, match="No variation in Hispanic"):
        reg.regression_att(df, treated=T, control=O, spec=reg.ModelSpec(("age", "hisp")))
    with pytest.raises(ValueError, match="different groups"):
        reg.pooled_ols(df, treated=T, control=T, spec=SPEC)


def test_overlap_diagnostics(synth):
    ranges = reg.covariate_ranges(synth, treated=T, control=O, covariates=["age", "u75"])
    assert list(ranges["variable"]) == ["Age", "No earnings 1975"]
    xc = np.random.default_rng(1).normal(0, 1, (2000, 2))
    assert reg.extrapolation_share(xc, xc[:200]) < 0.05
    assert reg.extrapolation_share(xc, xc[:200] + 6) == 1.0


# ------------------------------------------------------------------------------------- real data and publications
def test_real_data_selection_and_benchmark_consistency(data_dir):
    df = _real(data_dir, "nsw", ["cps"])
    res = reg.pooled_ols(df, treated="nsw:1", control="cps:0", spec=reg.PRESETS["lalonde"][1])
    assert res.sample.used == {"nsw:1": 297, "cps:0": 15_992}  # 425 randomized controls never enter
    assert reg.unavailable_covariates(df, ["nsw:1", "cps:0"]) == ["re74", "u74"]
    with pytest.raises(ValueError, match="not recorded"):
        reg.pooled_ols(df, treated="nsw:1", control="cps:0", spec=reg.PRESETS["dw"][1])
    dw = _real(data_dir, "nsw_dw", ["cps"])
    assert reg.unavailable_covariates(dw, ["nsw_dw:1", "cps:0"]) == []


@pytest.mark.parametrize("exp", ["nsw", "nsw_dw"])
def test_published_regression_estimates_are_reproduced(data_dir, exp):
    for pub in published_regression_for(exp):
        obs = [] if pub.comparison == BENCHMARK else [pub.comparison]
        control = f"{exp}:0" if pub.comparison == BENCHMARK else f"{pub.comparison}:0"
        res = reg.pooled_ols(_real(data_dir, exp, obs), treated=f"{exp}:1", control=control,
                             spec=reg.PRESETS[pub.preset][1], cov_type="nonrobust")
        est = res.treat_coef.estimate
        if pub.comparison in ("cps2", "cps3"):
            assert abs(est - pub.estimate) > 100  # NBER subsets differ from LaLonde's (documented)
        else:
            assert est == pytest.approx(pub.estimate, abs=5), pub
        if exp == "nsw" and pub.comparison in ("nsw", BENCHMARK, "psid", "psid2", "psid3"):
            assert res.treat_coef.se == pytest.approx(pub.se, abs=2)


# --------------------------------------------------------------------------------------------------- the page
def _page(state: dict | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    for k, v in (state or {}).items():
        at.session_state[k] = v
    at.run()
    at.switch_page(PAGE).run()
    return at


def _metrics(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def test_page_defaults_and_tab_a(data_dir):
    at = _page()
    assert not at.exception, at.exception
    m = _metrics(at)
    assert m["Experimental benchmark"] == "$886" and m["Unadjusted vs CPS-SSA-1"] == "−$8,870"
    assert "Regression-adjusted coefficient" in m
    assert [t.label for t in at.tabs][:2] == ["A. Pooled OLS", "B. Regression-based ATT"]
    assert any("Understanding this method" in md.value for md in at.markdown)
    assert at.dataframe  # coefficient table


def test_page_tab_b_regression_att(data_dir):
    at = _page({"reg_tabs": "B. Regression-based ATT", "reg_b_boot": 200})
    assert not at.exception, at.exception
    m = _metrics(at)
    assert m["Experimental benchmark"] == "$886" and m["Observed mean, NSW treated"] == "$5,976"
    assert "Regression-based ATT" in m and "Mean predicted untreated" in m


def test_page_dw_with_interactions_and_published_preset(data_dir):
    at = _page({"reg_exp": "nsw_dw", "reg_obs": "psid", "reg_a_form": "interactions",
                "reg_a_int_nsw_dw": ["re75", "age"]})
    assert not at.exception, at.exception
    m = _metrics(at)
    assert m["Experimental benchmark"] == "$1,794" and m["Unadjusted vs PSID-1"] == "−$15,205"
    assert "Average adjusted effect (treated)" in m
    # Apply the D&W preset: all covariates linearly reproduces D&W's PSID estimate ($4).
    at.button(key="reg_a_preset_dw").click().run()
    assert not at.exception, at.exception
    assert _metrics(at)["Regression-adjusted coefficient"] == "$4"


def test_page_original_nsw_does_not_offer_1974_earnings(data_dir):
    at = _page({"reg_exp": "nsw", "reg_obs": "psid3"})
    assert not at.exception, at.exception
    assert any("does not record 1974 earnings" in c.value for c in at.caption)
    assert at.button(key="reg_a_preset_dw").disabled
