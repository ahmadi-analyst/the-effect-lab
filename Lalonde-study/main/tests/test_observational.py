"""Phase 2: observational design, unadjusted comparisons, published-result checks and the page itself."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from streamlit.testing.v1 import AppTest

from causal_lab.analysis.balance import balance_table
from causal_lab.analysis.experimental import difference_in_means
from causal_lab.analysis.observational import UNADJUSTED_LABEL, unadjusted_comparisons
from causal_lab.data import (
    OBSERVATIONAL_SOURCES, SOURCES, DataLoadError, SelectionError, assemble, load_source, make_observational_design,
    series_availability,
)
from causal_lab.data.published import BENCHMARK, PUBLISHED, published_for
from causal_lab.data.schema import BASELINE_COVARIATES, BINARY_COVARIATES

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGE = "app_pages/observational.py"


@pytest.fixture(scope="module")
def loaded(data_dir):
    return {k: load_source(s, data_dir) for k, s in SOURCES.items()}


def _frame(loaded, experimental, observational=OBSERVATIONAL_SOURCES):
    design = make_observational_design(experimental, observational)
    return design, assemble({k: loaded[k] for k in design.sources}, design.series())


def _compare(df, design, **kw):
    return unadjusted_comparisons(
        df, treated=design.treated.id, benchmark=design.benchmark_control.id,
        comparisons={s.id: s.file.short for s in design.comparisons}, labels={}, **kw)


# ------------------------------------------------------------------ 1-2 · sample construction
@pytest.mark.parametrize("exp,n_t,n_c", [("nsw", 297, 425), ("nsw_dw", 185, 260)])
def test_treated_and_benchmark_control_extraction(loaded, exp, n_t, n_c):
    design, df = _frame(loaded, exp, ())
    counts = df["series"].value_counts().to_dict()
    assert counts == {f"{exp}:1": n_t, f"{exp}:0": n_c}
    assert (df.loc[df["series"] == f"{exp}:1", "treat"] == 1).all()
    assert set(df["source_file"]) == {SOURCES[exp].filename}  # the other NSW sample is never substituted


def test_each_observational_comparison_is_its_own_file(loaded):
    design, df = _frame(loaded, "nsw_dw", ["psid3", "cps"])  # click order does not matter
    assert [s.id for s in design.series()] == ["nsw_dw:1", "nsw_dw:0", "cps:0", "psid3:0"]
    for key in ("cps", "psid3"):
        rows = df[df["series"] == f"{key}:0"]
        assert len(rows) == SOURCES[key].expected_counts[0]
        assert set(rows["source_file"]) == {SOURCES[key].filename}
        assert set(rows["role"]) == {"observational control"}
    assert set(df.loc[df["series"] == "nsw_dw:0", "role"]) == {"experimental control"}


@pytest.mark.parametrize("args", [("cps", ["psid"]), ("nsw", ["nsw_dw"]), ("nsw", ["cps", "cps"]),
                                  ("nsw", ["bogus"]), ("bogus", [])])
def test_invalid_designs_raise(args):
    with pytest.raises(SelectionError):
        make_observational_design(*args)


def test_no_group_cap_for_tabulated_comparisons():
    assert len(make_observational_design("nsw", OBSERVATIONAL_SOURCES).series()) == 8


# ------------------------------------------------------------------ 3-5 · estimates
def test_difference_in_means_against_independent_computation(loaded):
    design, df = _frame(loaded, "nsw", ["cps3"])
    t = df.loc[df["series"] == "nsw:1", "re78"].to_numpy(float)
    o = df.loc[df["series"] == "cps3:0", "re78"].to_numpy(float)
    res = _compare(df, design, conf_level=0.95).observational[0].result
    se = np.sqrt(t.var(ddof=1) / len(t) + o.var(ddof=1) / len(o))
    ref = stats.ttest_ind(t, o, equal_var=False)
    assert res.estimate == pytest.approx(t.mean() - o.mean())
    assert res.se == pytest.approx(se)
    assert res.p_value == pytest.approx(ref.pvalue)
    ci = ref.confidence_interval(0.95)
    assert (res.ci_low, res.ci_high) == pytest.approx((ci.low, ci.high))
    pooled = _compare(df, design, method="pooled").observational[0].result
    ref_p = stats.ttest_ind(t, o, equal_var=True)
    assert pooled.p_value == pytest.approx(ref_p.pvalue)
    assert pooled.se == pytest.approx(pooled.estimate / ref_p.statistic)


@pytest.mark.parametrize("level", [0.90, 0.95, 0.99])
def test_ci_width_follows_confidence_level(loaded, level):
    design, df = _frame(loaded, "nsw", ["psid"])
    r = _compare(df, design, conf_level=level).observational[0].result
    assert (r.ci_high - r.ci_low) / 2 == pytest.approx(stats.t.ppf(0.5 + level / 2, r.df) * r.se)


@pytest.mark.parametrize("exp", ["nsw", "nsw_dw"])
def test_benchmark_is_the_phase1_calculation_for_the_selected_sample(loaded, exp):
    design, df = _frame(loaded, exp)
    cmp = _compare(df, design)
    phase1 = difference_in_means(loaded[exp].group(1)["re78"], loaded[exp].group(0)["re78"])
    assert cmp.benchmark.result == phase1
    assert cmp.benchmark.kind == "experimental" and cmp.benchmark.discrepancy_result is None


def test_discrepancy_is_estimate_minus_benchmark(loaded):
    design, df = _frame(loaded, "nsw_dw")
    cmp = _compare(df, design)
    for row in cmp.observational:
        assert row.kind == "observational" and row.estimand_label == UNADJUSTED_LABEL
        assert row.discrepancy == pytest.approx(row.result.estimate - cmp.benchmark.result.estimate)
        # ... which equals randomized-control mean minus observational mean, an independent-samples contrast.
        assert row.discrepancy == pytest.approx(cmp.benchmark.result.control.mean - row.result.control.mean)
        assert row.discrepancy_result.control.n == row.result.control.n


def test_results_table_has_benchmark_first(loaded):
    design, df = _frame(loaded, "nsw", ["psid", "cps"])
    table = _compare(df, design).to_frame()
    assert list(table["design"]) == ["experimental", "observational", "observational"]
    assert list(table["comparison_group"])[1:] == ["CPS-SSA-1", "PSID-1"]
    assert np.isnan(table.loc[0, "discrepancy"]) and table["discrepancy"].iloc[1:].notna().all()
    assert {"treated_n", "control_n", "mean_treated", "mean_control", "sd_treated", "sd_control", "difference",
            "se", "ci_low_95%", "ci_high_95%"} <= set(table.columns)


def test_observational_group_too_small_is_skipped_not_fatal():
    df = pd.DataFrame({"series": ["t"] * 3 + ["c"] * 3 + ["o"], "re78": [1.0, 2, 3, 0, 1, 2, 5]})
    cmp = unadjusted_comparisons(df, treated="t", benchmark="c", comparisons={"o": "O"}, labels={})
    assert cmp.observational == () and "o" in cmp.skipped
    with pytest.raises(ValueError):  # an empty benchmark group cannot be estimated
        unadjusted_comparisons(df, treated="t", benchmark="missing", comparisons={}, labels={})
    with pytest.raises(ValueError):  # the randomized control can never be an observational comparison
        unadjusted_comparisons(df, treated="t", benchmark="c", comparisons={"c": "C"}, labels={})


# ------------------------------------------------------------------ 6-7 · covariates and re74
def test_re74_unavailable_for_original_nsw_only(loaded):
    design, df = _frame(loaded, "nsw")
    has = series_availability(df, design.series(), "re74")
    assert has == {"nsw:1": False, "nsw:0": False, **{f"{k}:0": True for k in OBSERVATIONAL_SOURCES}}
    design_dw, df_dw = _frame(loaded, "nsw_dw")
    assert all(series_availability(df_dw, design_dw.series(), "re74").values())


def test_smd_skips_missing_re74_instead_of_comparing(loaded):
    design, df = _frame(loaded, "nsw", ["cps"])
    bal = balance_table(df, BASELINE_COVARIATES, BINARY_COVARIATES, reference="nsw:1",
                        comparisons={"nsw:0": "control", "cps:0": "CPS"})
    re74 = bal[bal["variable"] == "re74"]
    assert re74["smd"].isna().all() and set(re74["flag"]) == {"not measured in one group"}
    assert bal[bal["variable"] != "re74"]["smd"].notna().all()


# ------------------------------------------------------------------ 8 · missing files
def test_missing_observational_file_raises(tmp_path):
    with pytest.raises(DataLoadError, match="Missing data file"):
        load_source(SOURCES["psid2"], tmp_path)


# ------------------------------------------------------------------ published results
def _published_rows():
    return [(p.experimental, p.comparison) for p in PUBLISHED]


@pytest.mark.parametrize("exp,comparison", _published_rows(), ids=lambda x: str(x))
def test_reproduces_published_estimates(loaded, exp, comparison):
    pub = published_for(exp)[comparison]
    design, df = _frame(loaded, exp)
    cmp = _compare(df, design)
    row = cmp.benchmark if comparison == BENCHMARK else next(r for r in cmp.observational
                                                            if r.id == f"{comparison}:0")
    if exp == "nsw" and comparison in ("cps2", "cps3"):
        # Documented difference: NBER subsets are not LaLonde's exact subsets.
        assert abs(row.result.estimate - pub.estimate) > 50 and pub.note
    else:
        assert round(row.result.estimate) == pub.estimate


def test_published_standard_errors_match_pooled_or_welch(loaded):
    for exp in ("nsw", "nsw_dw"):
        design, df = _frame(loaded, exp)
        rows = {m: _compare(df, design, method=m) for m in ("pooled", "welch")}
        for key, pub in published_for(exp).items():
            if exp == "nsw" and key in ("cps2", "cps3"):
                continue
            ses = []
            for m in rows:
                c = rows[m]
                r = c.benchmark if key == BENCHMARK else next(x for x in c.observational if x.id == f"{key}:0")
                ses.append(r.result.se)
            assert min(abs(s - pub.se) for s in ses) <= 5, (exp, key, ses, pub.se)


# ------------------------------------------------------------------ the page
def _page(sources=None, **state) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    if sources is not None:
        at.session_state["ws_sources"] = sources
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    at.switch_page(PAGE).run()
    return at


def _metrics(at):
    return {m.label: m.value for m in at.metric}


def test_page_defaults_and_benchmark_follows_sample(data_dir):
    at = _page(["nsw"])
    assert not at.exception, at.exception
    m = _metrics(at)
    assert m["Experimental benchmark"] == "$886"
    assert m["vs CPS-SSA-1"] == "−$8,870" and m["vs PSID-1"] == "−$15,578"
    at.radio(key="obs_exp").set_value("nsw_dw").run()
    assert not at.exception
    m = _metrics(at)
    assert m["Experimental benchmark"] == "$1,794" and m["vs CPS-SSA-1"] == "−$8,498"


def test_page_starts_from_phase1_selection(data_dir):
    at = _page(["nsw_dw", "psid3"])
    assert at.radio(key="obs_exp").value == "nsw_dw"
    assert at.checkbox(key="obs_ds_psid3").value and not at.checkbox(key="obs_ds_cps").value


def test_page_all_groups_every_tab_and_plot(data_dir):
    at = _page(["nsw"])
    for k in OBSERVATIONAL_SOURCES:
        at.checkbox(key=f"obs_ds_{k}").check()
    at.run()
    assert not at.exception
    assert len([m for m in at.metric if m.label.startswith("vs ")]) == 6
    for plot in ("Histogram", "Density", "ECDF", "Box"):
        next(b for b in at.get("button_group") if b.key == "obs_re78_plot").set_value(plot).run()
        assert not at.exception, (plot, at.exception)
    next(b for b in at.get("button_group") if b.key == "obs_re78_scale").set_value("log10(1 + $)").run()
    assert not at.exception
    at.session_state["obs_tabs"] = "Covariates"
    at.run()
    for v in BASELINE_COVARIATES:
        at.selectbox(key="obs_cov").set_value(v).run()
        assert not at.exception, (v, at.exception)
    # Original NSW has no re74: a warning instead of a misleading chart.
    at.selectbox(key="obs_cov").set_value("re74").run()
    assert any("not recorded" in w.value for w in at.warning)
    assert not any(c.key == "obs_cov_fig" for c in at.get("plotly_chart"))
    at.session_state["obs_tabs"] = "Covariate balance (SMD)"
    at.run()
    for ref in ("treated", "control"):
        next(b for b in at.get("button_group") if b.key == "obs_bal_ref").set_value(ref).run()
        assert not at.exception, (ref, at.exception)


def test_page_benchmark_only_and_level_change(data_dir):
    at = _page(["nsw"])
    for k in ("cps", "psid"):
        at.checkbox(key=f"obs_ds_{k}").uncheck()
    at.run()
    assert not at.exception
    assert any("Select at least one" in i.value for i in at.info)
    assert _metrics(at)["Experimental benchmark"] == "$886"
    next(b for b in at.get("button_group") if b.key == "obs_level").set_value(0.99).run()
    assert not at.exception


def test_phase1_pages_still_render_after_visiting_phase2(data_dir):
    at = _page(["nsw", "cps"])
    for page in ("app_pages/data_explorer.py", "app_pages/balance.py", "app_pages/experimental_benchmark.py"):
        at.switch_page(page).run()
        assert not at.exception, (page, at.exception)
    at.switch_page(PAGE).run()
    assert not at.exception
