"""Headless tests of the Streamlit app: navigation-only sidebar, dataset workspace, every page."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from causal_lab.data import SOURCES

APP = str(Path(__file__).resolve().parent.parent / "app.py")
EXPLORER, BALANCE, BENCH = "app_pages/data_explorer.py", "app_pages/balance.py", "app_pages/experimental_benchmark.py"
FUTURE = ["observational", "regression", "matching", "weighting", "advanced", "comparison"]

# Representative selections: single files, experimental + observational, max of three.
# Over-limit stored selections (e.g. NSW Both + two more) are narrowed by the picker, so they must render too.
SELECTIONS = [["nsw"], ["nsw_dw"], ["cps"], ["nsw", "psid"], ["nsw_dw", "cps3"], ["nsw", "nsw_dw", "cps2"],
              ["cps", "cps2", "psid3"], ["nsw", "psid", "psid2"]]


def _run(page: str, sources: list[str] | None = None, groups: dict | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=90)
    if sources is not None:
        at.session_state["ws_sources"] = list(sources)
    if groups is not None:
        at.session_state["ws_groups"] = {"nsw": "Both", "nsw_dw": "Both", **groups}
    at.run()
    if page != EXPLORER:
        at.switch_page(page).run()
    return at


def _texts(at: AppTest) -> str:
    return " ".join(str(m.value) for m in at.markdown) + " " + " ".join(str(c.value) for c in at.caption)


def test_sidebar_has_navigation_only(data_dir):
    at = _run(EXPLORER)
    assert not at.sidebar.selectbox and not at.sidebar.checkbox and not at.sidebar.markdown


@pytest.mark.parametrize("sources", SELECTIONS, ids=lambda s: "+".join(s))
@pytest.mark.parametrize("page", [EXPLORER, BALANCE, BENCH])
def test_pages_render(data_dir, page, sources):
    at = _run(page, sources)
    assert not at.exception, at.exception


def test_summary_bars_show_name_n_and_type(data_dir):
    at = _run(EXPLORER, ["nsw", "cps"])
    text = _texts(at)
    assert "n = 722" in text and "n = 15,992" in text
    assert "Current Population Survey – Social Security Administration File (CPS-SSA-1)" in text
    at = _run(EXPLORER, ["psid3"])
    assert "Panel Study of Income Dynamics (PSID-3)" in _texts(at) and "n = 128" in _texts(at)


def test_group_choice_changes_n(data_dir):
    at = _run(EXPLORER, ["nsw"], {"nsw": "Treated"})
    assert "n = 297" in _texts(at) and "n = 722" not in _texts(at)


def test_both_counts_as_two_groups(data_dir):
    at = _run(EXPLORER, ["nsw"])                          # NSW Both: 2 of 3 slots
    at.checkbox(key="explorer_ds_cps").check().run()      # 3 of 3
    assert at.session_state["ws_sources"] == ["nsw", "cps"]
    others = [k for k in SOURCES if k not in ("nsw", "cps")]
    assert all(at.checkbox(key=f"explorer_ds_{k}").disabled for k in others)
    at.checkbox(key="explorer_ds_cps").uncheck().run()
    assert not at.checkbox(key="explorer_ds_psid").disabled


def test_experimental_file_with_one_slot_left_starts_as_treated(data_dir):
    at = _run(EXPLORER, ["nsw", "cps"], {"nsw": "Treated"})   # 2 used
    at.checkbox(key="explorer_ds_nsw_dw").check().run()
    assert at.session_state["ws_sources"] == ["nsw", "cps", "nsw_dw"]
    assert at.session_state["ws_groups"]["nsw_dw"] == "Treated"
    assert not at.exception


def test_switching_to_both_blocked_when_full(data_dir):
    at = _run(EXPLORER, ["nsw", "cps", "psid"], {"nsw": "Treated"})   # 3 used
    at.selectbox(key="explorer_grp_nsw").set_value("Both").run()
    assert at.session_state["ws_groups"]["nsw"] == "Treated"
    assert not at.exception


def test_over_limit_state_is_narrowed(data_dir):
    at = _run(EXPLORER, ["nsw", "nsw_dw", "cps"])          # 2 + 2 + 1 stored
    assert not at.exception
    groups, sources = at.session_state["ws_groups"], at.session_state["ws_sources"]
    used = sum(2 if (k in ("nsw", "nsw_dw") and groups[k] == "Both") else 1 for k in sources)
    assert used <= 3


def test_selection_shared_across_labs(data_dir):
    at = _run(EXPLORER, ["nsw"], {"nsw": "Treated"})
    at.checkbox(key="explorer_ds_psid2").check().run()
    at.switch_page(BALANCE).run()
    assert at.checkbox(key="balance_ds_psid2").value and at.checkbox(key="balance_ds_nsw").value
    assert not at.exception


def test_empty_selection_prompts(data_dir):
    at = _run(EXPLORER, [])
    assert any("Select at least one dataset" in i.value for i in at.info)


def test_balance_needs_two_groups(data_dir):
    at = _run(BALANCE, ["cps"])
    assert any("at least 2" in i.value for i in at.info)


def test_benchmark_estimates(data_dir):
    at = _run(BENCH, ["nsw", "nsw_dw", "cps"])
    values = {m.label: m.value for m in at.metric}
    diffs = [m.value for m in at.metric if m.label == "Difference"]
    assert diffs == ["$886", "$1,794"]


def test_benchmark_ignores_observational(data_dir):
    at = _run(BENCH, ["cps", "psid"])
    assert [m.value for m in at.metric if m.label == "Difference"] == ["$886"]  # NSW only, never CPS/PSID


@pytest.mark.parametrize("name", FUTURE)
def test_placeholders_render(data_dir, name):
    at = _run(f"app_pages/future/{name}.py")
    assert not at.exception
    assert any("Not active yet" in w.value for w in at.warning)


@pytest.mark.parametrize("sources", [["nsw", "nsw_dw", "psid3"], ["cps3", "psid"]], ids=lambda s: "+".join(s))
def test_explorer_every_variable_plot_and_summary(data_dir, sources):
    at = _run(EXPLORER, sources)
    for v in at.selectbox(key="exp_var").options:
        at.selectbox(key="exp_var").set_value(v).run()
        assert not at.exception, (v, at.exception)
        if not any(b.key == "exp_plot" for b in at.get("button_group")):
            continue  # binary variable
        for p in ["Histogram", "Density", "ECDF", "Box", "Violin"]:
            next(b for b in at.get("button_group") if b.key == "exp_plot").set_value(p).run()
            assert not at.exception, (v, p, at.exception)
    at.session_state["exp_tabs"] = "Summary table"
    at.run()
    next(b for b in at.get("button_group") if b.key == "sum_view").set_value("Full statistics").run()
    assert not at.exception


def test_balance_reference_switch(data_dir):
    at = _run(BALANCE, ["nsw", "psid"])
    labels = at.selectbox(key="bal_ref").options
    assert labels == ["NSW treated", "NSW control", "PSID-1"]
    for i in range(len(labels)):
        at.selectbox(key="bal_ref").select_index(i).run()
        assert not at.exception, (labels[i], at.exception)


TABS = {"Distributions": "exp_var", "Summary table": "sum_view", "Data & download": "dl_table", "Checks & dictionary": None}


@pytest.mark.parametrize("tab", TABS)
def test_only_the_open_explorer_tab_is_computed(data_dir, tab):
    at = AppTest.from_file(APP, default_timeout=90)
    at.session_state["ws_sources"] = ["nsw", "cps"]
    at.session_state["exp_tabs"] = tab
    at.run()
    assert not at.exception
    keys = {w.key for kind in ("selectbox", "button_group", "download_button") for w in at.get(kind)}
    assert {k for k in TABS.values() if k in keys} == {k for t, k in TABS.items() if t == tab and k}


def test_controls_survive_page_switch(data_dir):
    at = _run(EXPLORER, ["nsw", "cps"])
    at.selectbox(key="exp_var").set_value("re75").run()
    at.switch_page(BALANCE).run()
    at.switch_page(EXPLORER).run()
    assert at.selectbox(key="exp_var").value == "re75"


def test_persisted_choice_no_longer_available_falls_back(data_dir):
    at = _run(EXPLORER, ["nsw_dw"], {"nsw": "Treated"})
    at.selectbox(key="exp_var").set_value("re74").run()
    at.checkbox(key="explorer_ds_nsw").check().run()
    at.checkbox(key="explorer_ds_nsw_dw").uncheck().run()   # NSW alone has no re74
    assert not at.exception and at.selectbox(key="exp_var").value != "re74"


def test_persisted_reference_falls_back_when_group_removed(data_dir):
    at = _run(BALANCE, ["nsw", "psid"])
    at.selectbox(key="bal_ref").set_value("psid:0").run()
    at.checkbox(key="balance_ds_psid").uncheck().run()
    assert not at.exception and at.selectbox(key="bal_ref").value in ("nsw:1", "nsw:0")


def test_empty_selection_still_shows_title(data_dir):
    assert "Data explorer" in _run(EXPLORER, []).title[0].value
