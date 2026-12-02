"""Statistical function tests: hand-computed values, scipy cross-checks, published results."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from causal_lab.analysis import descriptives as desc
from causal_lab.analysis.balance import balance_table, smd
from causal_lab.analysis.experimental import difference_in_means
from causal_lab.data import SOURCES, assemble, load_source, make_selection
from causal_lab.data.schema import BINARY_COVARIATES

RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- descriptives
def test_describe_continuous_basic():
    s = pd.Series([0.0, 0.0, 2.0, 4.0, np.nan])
    d = desc.describe_continuous(s)
    assert d["n"] == 4 and d["missing"] == 1
    assert d["mean"] == pytest.approx(1.5)
    assert d["sd"] == pytest.approx(np.std([0, 0, 2, 4], ddof=1))
    assert d["median"] == pytest.approx(1.0)
    assert d["share_zero"] == pytest.approx(0.5)


def test_describe_empty_and_single():
    assert np.isnan(desc.describe_continuous(pd.Series([], dtype=float))["mean"])
    assert np.isnan(desc.describe_continuous(pd.Series([3.0]))["sd"])
    assert np.isnan(desc.describe_binary(pd.Series([], dtype=float))["proportion"])


def test_binary_counts():
    df = pd.DataFrame({"treat": [1, 1, 1, 0, 0], "x": [1, 0, 1, 0, 0]})
    c = desc.binary_counts(df, "x", {1: "T", 0: "C"}, group_col="treat")
    ones = c[c["value"] == 1].set_index("group")
    assert ones.loc["T", "proportion"] == pytest.approx(2 / 3)
    assert ones.loc["C", "count"] == 0


def test_histogram_percent_sums_to_100():
    x = pd.Series(RNG.normal(size=500))
    edges = desc.shared_bin_edges([x.to_numpy()], 20)
    assert desc.histogram(x, edges)["percent"].sum() == pytest.approx(100)


def test_ecdf_and_kde_edge_cases():
    e = desc.ecdf(pd.Series([3, 1, 2]))
    assert list(e["x"]) == [1, 2, 3] and list(e["F"]) == pytest.approx([1 / 3, 2 / 3, 1])
    assert desc.kde_curve(pd.Series([5.0, 5.0, 5.0]), np.linspace(0, 10, 5)) is None


# --------------------------------------------------------------------- balance
def test_smd_continuous_by_hand():
    t, c = pd.Series([1.0, 2.0, 3.0]), pd.Series([2.0, 3.0, 4.0, 5.0])
    expected = (2.0 - 3.5) / np.sqrt((np.var(t, ddof=1) + np.var(c, ddof=1)) / 2)
    assert smd(t, c, binary=False)["smd"] == pytest.approx(expected)


def test_smd_binary_by_hand():
    t, c = pd.Series([1, 1, 0, 0]), pd.Series([1, 0, 0, 0])
    expected = (0.5 - 0.25) / np.sqrt((0.25 + 0.1875) / 2)
    assert smd(t, c, binary=True)["smd"] == pytest.approx(expected)


def test_smd_zero_variance_and_tiny_groups():
    same = smd(pd.Series([1.0, 1.0]), pd.Series([1.0, 1.0]), binary=False)
    assert same["smd"] == 0 and "zero variance" in same["flag"]
    differ = smd(pd.Series([1.0, 1.0]), pd.Series([2.0, 2.0]), binary=False)
    assert np.isnan(differ["smd"]) and differ["flag"]
    tiny = smd(pd.Series([1.0]), pd.Series([2.0, 3.0]), binary=False)
    assert np.isnan(tiny["smd"]) and "fewer than" in tiny["flag"]


def test_smd_is_scale_invariant():
    t, c = pd.Series(RNG.normal(1, 2, 50)), pd.Series(RNG.normal(0, 2, 60))
    assert smd(t, c, False)["smd"] == pytest.approx(smd(t * 1000, c * 1000, False)["smd"])


# -------------------------------------------------------------- experimental
def test_welch_matches_scipy():
    t, c = RNG.normal(5, 2, 40), RNG.normal(4, 3, 55)
    r = difference_in_means(t, c)
    ref = stats.ttest_ind(t, c, equal_var=False)
    assert r.t_stat == pytest.approx(ref.statistic)
    assert r.p_value == pytest.approx(ref.pvalue)
    ci = ref.confidence_interval(0.95)
    assert (r.ci_low, r.ci_high) == pytest.approx((ci.low, ci.high))


def test_pooled_matches_scipy():
    t, c = RNG.normal(5, 2, 40), RNG.normal(4, 2, 55)
    r = difference_in_means(t, c, method="pooled", conf_level=0.9)
    ref = stats.ttest_ind(t, c, equal_var=True)
    assert r.p_value == pytest.approx(ref.pvalue)
    ci = ref.confidence_interval(0.9)
    assert (r.ci_low, r.ci_high) == pytest.approx((ci.low, ci.high))


def test_difference_in_means_input_errors():
    with pytest.raises(ValueError):
        difference_in_means([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        difference_in_means([1.0, 2.0], [1.0, 2.0], conf_level=1.5)


def test_constant_outcomes_do_not_crash():
    r = difference_in_means([1.0, 1.0], [1.0, 1.0])
    assert r.estimate == 0 and np.isnan(r.p_value)


@pytest.mark.parametrize("key,expected", [("nsw", 886.3), ("nsw_dw", 1794.3)])
def test_published_experimental_estimates(data_dir, key, expected):
    """LaLonde (1986): ~$886; Dehejia & Wahba (1999): ~$1,794."""
    d = load_source(SOURCES[key], data_dir)
    r = difference_in_means(d.group(1)["re78"], d.group(0)["re78"])
    assert r.estimate == pytest.approx(expected, abs=0.5)
    assert r.ci_low < r.estimate < r.ci_high


def test_balance_table_multi_comparison(data_dir):
    specs = make_selection(["nsw", "cps"]).series()
    df = assemble({k: load_source(SOURCES[k], data_dir) for k in ("nsw", "cps")}, specs)
    bal = balance_table(df, ["age", "black", "re74", "re75"], BINARY_COVARIATES, reference="nsw:1",
                        comparisons={"nsw:0": "NSW control", "cps:0": "CPS-SSA-1"})
    b = bal.set_index(["comparison_id", "variable"])
    assert abs(b.loc[("nsw:0", "black"), "smd"]) < 0.1   # randomized control: balanced
    assert b.loc[("cps:0", "black"), "smd"] > 1.5          # survey control: strong selection
    assert np.isnan(b.loc[("cps:0", "re74"), "smd"])       # NSW has no re74
    assert b.loc[("cps:0", "re74"), "flag"] == "not measured in one group"


def test_balance_reference_cannot_be_comparison():
    df = pd.DataFrame({"series": ["a", "b"], "x": [1.0, 2.0]})
    with pytest.raises(ValueError):
        balance_table(df, ["x"], [], reference="a", comparisons={"a": "A"})


def test_ecdf_thinning_is_lossless():
    from causal_lab.analysis.descriptives import ecdf
    from causal_lab.visualization.distributions import ecdf_figure
    from causal_lab.visualization.theme import LIGHT, SeriesStyle

    x = pd.Series([0.0] * 50 + [1, 2, 2, 2, 3])
    fig = ecdf_figure(pd.DataFrame({"series": "a", "v": x}), "v", [SeriesStyle("a", "A", "#000")], LIGHT, axis_title="v")
    full, t = ecdf(x), fig.data[0]
    assert len(t.x) == 6  # first and last point of each run of ties: 2 + 1 + 2 + 1
    for value in x.unique():
        assert np.isclose(np.array(t.y)[np.array(t.x) == value].max(), full.loc[full["x"] == value, "F"].max())
