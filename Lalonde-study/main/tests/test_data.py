"""Registry, selection, loader and validation tests (real files + synthetic edge cases)."""

from pathlib import Path

import pandas as pd
import pytest

from causal_lab.config import ENV_VAR, resolve_data_dir
from causal_lab.data import (
    MAX_GROUPS, SOURCES, DataLoadError, Role, SelectionError, assemble, availability, load_source,
    make_selection, series_availability,
)
from causal_lab.data.loader import normalize_frame
from causal_lab.data.validation import validate_source_frame


@pytest.fixture(scope="module")
def loaded(data_dir):
    return {k: load_source(s, data_dir) for k, s in SOURCES.items()}


# ---------------------------------------------------------------------- sources
@pytest.mark.parametrize("key", list(SOURCES))
def test_every_file_matches_published_counts(loaded, key):
    src, d = SOURCES[key], loaded[key]
    assert d.report.ok and not d.report.warnings
    assert d.frame["treat"].value_counts().to_dict() == src.expected_counts
    assert {"educ", "hisp"} <= set(d.frame.columns)
    assert ("re74" in d.frame.columns) == src.has_re74


def test_full_names():
    assert "Current Population Survey – Social Security Administration File" in SOURCES["cps"].name
    assert "Panel Study of Income Dynamics" in SOURCES["psid3"].name


def test_missing_file_raises(tmp_path):
    with pytest.raises(DataLoadError, match="Missing data file"):
        load_source(SOURCES["nsw"], tmp_path)


# -------------------------------------------------------------------- selection
def test_selection_order_and_groups():
    sel = make_selection(["psid", "nsw"], {"nsw": (0, 1)})  # 3 groups
    assert [s.id for s in sel.series()] == ["nsw:1", "nsw:0", "psid:0"]  # canonical, treated first
    assert [s.label for s in sel.series()] == ["NSW treated", "NSW control", "PSID-1"]
    assert [s.role for s in sel.series()] == [Role.EXPERIMENTAL_TREATED, Role.EXPERIMENTAL_CONTROL,
                                              Role.OBSERVATIONAL_CONTROL]


def test_selection_group_subset_and_defaults():
    assert [s.id for s in make_selection(["nsw_dw"], {"nsw_dw": (1,)}).series()] == ["nsw_dw:1"]
    assert [s.id for s in make_selection(["nsw_dw"]).series()] == ["nsw_dw:1", "nsw_dw:0"]
    # Observational files only have the control group, whatever is requested.
    assert [s.id for s in make_selection(["cps"], {"cps": (1,)}).series()] == ["cps:0"]


def test_selection_limits_count_groups():
    # Treated + control of one experimental file uses two of the MAX_GROUPS slots.
    assert len(make_selection(["nsw", "cps"]).series()) == MAX_GROUPS
    assert len(make_selection(["nsw", "nsw_dw", "cps"], {"nsw": (1,), "nsw_dw": (0,)}).series()) == 3
    assert len(make_selection(["cps", "psid", "psid3"]).series()) == 3
    with pytest.raises(SelectionError, match="counts as 2"):
        make_selection(["nsw", "cps", "psid"])          # 2 + 1 + 1
    with pytest.raises(SelectionError):
        make_selection(["nsw", "nsw_dw"])               # 2 + 2
    with pytest.raises(SelectionError):
        make_selection(["cps", "cps2", "cps3", "psid"])  # 4 files
    with pytest.raises(SelectionError):
        make_selection(["nsw", "nsw"], {"nsw": (1,)})
    with pytest.raises(SelectionError):
        make_selection(["bogus"])


# --------------------------------------------------------------------- assembly
def test_assemble_keeps_origin_and_never_mixes(loaded):
    sel = make_selection(["nsw", "nsw_dw", "cps3"], {"nsw": (1,), "nsw_dw": (0,)})
    df = assemble(loaded, sel.series())
    counts = df["series"].value_counts().to_dict()
    assert counts == {"nsw:1": 297, "nsw_dw:0": 260, "cps3:0": 429}
    assert (df.loc[df["series"] == "nsw:1", "source_file"] == "nsw.dta").all()
    assert (df.loc[df["series"] == "cps3:0", "role"] == Role.OBSERVATIONAL_CONTROL.value).all()


def test_re74_availability_per_series(loaded):
    specs = make_selection(["nsw", "psid"]).series()
    df = assemble(loaded, specs)
    assert series_availability(df, specs, "re74") == {"nsw:1": False, "nsw:0": False, "psid:0": True}
    assert availability(df, specs, "re74") == "partial"
    assert availability(df, specs, "re75") == "available"
    assert df.loc[df["source_file"] == "nsw.dta", "re74"].isna().all()  # not imputed


def test_assemble_empty():
    assert assemble({}, []).empty


# ------------------------------------------------------------------- validation
def _synthetic(n_t=3, n_c=3, drop=()):
    df = pd.DataFrame({
        "treat": [1] * n_t + [0] * n_c, "age": 30.0, "education": 10.0, "black": 1, "hispanic": 0,
        "married": 0, "nodegree": 1, "re74": 0.0, "re75": 0.0, "re78": 1000.0,
    })
    return normalize_frame(df.drop(columns=list(drop)))


def test_missing_required_variable_is_error():
    rep = validate_source_frame(_synthetic(drop=["re78"]), SOURCES["nsw_dw"])
    assert not rep.ok and "re78" in rep.errors[0].message


def test_bad_treat_values_are_error():
    df = _synthetic()
    df.loc[0, "treat"] = 2
    assert not validate_source_frame(df, SOURCES["nsw_dw"]).ok


def test_treated_rows_in_observational_file_are_error():
    assert not validate_source_frame(_synthetic(n_t=1, n_c=3), SOURCES["cps"]).ok


def test_count_mismatch_is_warning_not_error():
    rep = validate_source_frame(_synthetic(), SOURCES["nsw_dw"])
    assert rep.ok and rep.warnings


def test_invalid_file_raises_through_loader():
    with pytest.raises(DataLoadError):
        load_source(SOURCES["nsw_dw"], Path("."), reader=lambda s, d: _synthetic(drop=["age"]))


# ----------------------------------------------------------------------- config
def test_config_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_VAR, str(tmp_path))
    assert resolve_data_dir() == tmp_path.resolve()


def test_config_file(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)
    cfg = tmp_path / "causal_lab.toml"
    cfg.write_text('data_dir = "raw"\n')
    assert resolve_data_dir(config_file=cfg) == (tmp_path / "raw").resolve()
