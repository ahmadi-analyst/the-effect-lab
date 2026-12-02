"""Data explorer: overlay distributions and summaries of up to three selected groups."""

import pandas as pd
import streamlit as st

from causal_lab.analysis import descriptives as desc
from causal_lab.data import SOURCES, series_availability
from causal_lab.data.schema import ALL_ANALYSIS_VARIABLES, VARIABLES, is_binary
from causal_lab.ui import components as ui
from causal_lab.visualization import distributions as viz

ws = ui.workspace("explorer", "Data explorer", "Who is in each dataset, and how do the selected groups compare?",
                  ":material/table_chart:")
df = ws.data
pal = ui.pal()
available = {v: series_availability(df, ws.specs, v) for v in ALL_ANALYSIS_VARIABLES}


# Cached results are keyed by ``cache_key`` (series + file stamps); ``_df`` itself is not hashed.
@st.cache_data(show_spinner=False, max_entries=64)
def density(_df, cache_key, variable, shown, pal, axis_title, scale):
    return viz.density_figure(_df, variable, shown, pal, axis_title=axis_title, scale=scale)


@st.cache_data(show_spinner=False, max_entries=32)
def summary_table(_df, cache_key, labels, available):
    rows = []
    for v in ALL_ANALYSIS_VARIABLES:
        groups = {i: label for i, label in labels.items() if available[v][i]}
        if groups:
            s = desc.summary_by_group(_df, v, is_binary(v), groups)
            s.insert(0, "variable", v)
            rows.append(s)
    full = pd.concat(rows, ignore_index=True)
    if "proportion" in full:
        full["mean"] = full["mean"].fillna(full["proportion"])
    return full


def distributions() -> None:
    options = [v for v in ALL_ANALYSIS_VARIABLES if any(available[v].values())]
    controls = st.container(horizontal=True, vertical_alignment="bottom", gap="medium")
    variable = controls.selectbox("Variable", options, format_func=ui.var_label, key="exp_var", width=260,
                                  persist_state="session")
    meta = VARIABLES[variable]
    binary = is_binary(variable)

    has = available[variable]
    shown = [s for s in ws.styles if has[s.id]]
    missing = [s.label for s in ws.styles if not has[s.id]]
    if missing:
        st.warning(f"`{variable}` is not measured for: {', '.join(missing)}. Those groups are left out of this view "
                   "(not imputed).", icon=":material/block:")

    alt = f"{meta.label} by group: {', '.join(s.label for s in shown)}"
    plot_type = None
    if not binary:
        plot_type = controls.segmented_control("Plot", ["Histogram", "Density", "ECDF", "Box", "Violin"],
                                               default="Histogram", key="exp_plot", required=True, persist_state="session")

    st.caption(f"**{ui.var_label(variable)}**: {meta.description}")
    with st.container():
        if binary:
            counts = desc.binary_counts(df, variable, {s.id: s.label for s in shown})
            ui.show_plot(viz.binary_figure(counts, shown, pal, label=meta.label), key="exp_fig_bin", alt=alt)
        else:
            fmt = ",.0f" if meta.is_earnings else ",.1f"
            axis_title = meta.label + (f" ({meta.unit})" if meta.unit else "")
            row = st.container(horizontal=True, vertical_alignment="bottom", gap="medium")
            scale = "linear"
            if plot_type == "Histogram":
                bins = row.slider("Bins", 5, 100, 30, key="exp_bins", width=170, persist_state="session")
                layout = row.segmented_control("Layout", ["overlay", "side-by-side"], default="overlay", required=True,
                                               format_func=str.capitalize, key="exp_layout", persist_state="session")
                norm = row.segmented_control("Y axis", ["percent", "count"], default="percent", required=True,
                                             format_func=str.capitalize, key="exp_norm", persist_state="session",
                                             help="Percent of each group, so groups of very different size are comparable.")
            if meta.is_earnings and row.toggle("Log-like scale", key="exp_log", persist_state="session",
                                               help="Plots log10(1 + earnings), so zero earnings stay at $0."):
                scale = "log1p"
            if plot_type == "Histogram":
                fig = viz.histogram_figure(df, variable, shown, pal, axis_title=axis_title, bins=bins,
                                           layout=layout, norm=norm, scale=scale, value_format=fmt)
            elif plot_type == "Density":
                fig, skipped = density(df, ws.cache_key, variable, shown, pal, axis_title, scale)
                if skipped:
                    st.warning(f"Density not estimable (fewer than 2 distinct values) for: {', '.join(skipped)}.")
                if meta.is_earnings:
                    st.caption("Earnings have a point mass at $0; a smooth density blurs it. The ECDF shows it exactly.")
            elif plot_type == "ECDF":
                fig = viz.ecdf_figure(df, variable, shown, pal, axis_title=axis_title, scale=scale, value_format=fmt)
            else:
                fig = viz.box_violin_figure(df, variable, shown, pal, axis_title=axis_title,
                                            kind="violin" if plot_type == "Violin" else "box", scale=scale)
            ui.show_plot(fig, key="exp_fig", alt=f"{plot_type} of {alt}")

    # Statistics for the plotted variable, one row per group (full width so 3+ groups fit).
    summ = desc.summary_by_group(df, variable, binary, {s.id: s.label for s in shown}).drop(columns="group_id")
    int_cols = {c: st.column_config.NumberColumn(format="%d") for c in ("n", "missing", "count")}
    if binary:
        st.dataframe(summ[["group", "n", "missing", "count", "proportion"]], hide_index=True, column_config=int_cols | {
            "count": st.column_config.NumberColumn("count = 1", format="%d"),
            "proportion": st.column_config.NumberColumn(format="percent")}, alt="Share with value 1 by group")
    else:
        fmt_col = "localized" if meta.is_earnings else "%.4g"
        cols = ["group", "n", "missing", "mean", "sd", "min", "q1", "median", "q3", "max"] + (["share_zero"] if meta.is_earnings else [])
        st.dataframe(summ[cols], hide_index=True, column_config=int_cols | {
            c: st.column_config.NumberColumn(format=fmt_col) for c in ("mean", "sd", "min", "q1", "median", "q3", "max")
        } | {"share_zero": st.column_config.NumberColumn("share $0", format="percent")}, alt="Descriptive statistics by group")

    ui.concept_section(
        "Each selected group is drawn separately in its own color. Comparison (control) groups use dashed lines. "
        "Histograms use **percent of group** by default because group sizes range from 128 (PSID-3) to "
        "15,992 (CPS-SSA-1).",
        "None. This page is descriptive.",
        "Differences between distributions show how the groups differ. They are not treatment effects. "
        "`re78` is measured *after* the program, so treated-vs-comparison differences in it mix any program effect "
        "with pre-existing differences, unless the comparison group is the randomized control from the same experiment.",
    )


def summary() -> None:
    full = summary_table(df, ws.cache_key, ws.labels, available)

    view = st.segmented_control("Layout", ["Means side by side", "Full statistics"], default="Means side by side",
                                key="sum_view", required=True, persist_state="session")
    if view == "Means side by side":
        wide = full.pivot(index="variable", columns="group", values="mean")
        wide = wide.reindex(index=[v for v in ALL_ANALYSIS_VARIABLES if v in wide.index],
                            columns=[s.label for s in ws.specs if s.label in wide.columns])
        n_row = full.drop_duplicates("group").set_index("group")["n"]
        st.caption("Mean of each variable by group. Binary variables show the proportion with value 1. "
                   "Blank = not measured for that group.")
        st.dataframe(wide.rename(index=ui.var_label), column_config={c: st.column_config.NumberColumn(format="%.4g")
                                                                    for c in wide.columns}, alt="Mean of each variable by group")
        st.caption("Group sizes: " + ", ".join(f"{g} n = {int(n):,}" for g, n in n_row.items()) + ".")
    else:
        cols = ["variable", "group", "n", "missing", "mean", "sd", "min", "q1", "median", "q3", "max", "share_zero", "count"]
        st.dataframe(full[[c for c in cols if c in full.columns]], hide_index=True, column_config={
            c: st.column_config.NumberColumn(format="%.4g") for c in ["mean", "sd", "min", "q1", "median", "q3", "max"]
        } | {c: st.column_config.NumberColumn(format="%d") for c in ["n", "missing", "count"]}
          | {"share_zero": st.column_config.NumberColumn(format="percent")}, alt="Full statistics by variable and group")
        st.caption("For binary variables, `mean` is the proportion with value 1 and `count` the number of ones.")
    ui.csv_download(full.drop(columns="group_id"), "Download summary (CSV)", "summary_selected_groups.csv", key="dl_summary")


def data_download() -> None:
    comp = df.groupby(["series_label", "role", "source_file"], sort=False).size().rename("n").reset_index()
    st.markdown("**Composition**")
    st.dataframe(comp, hide_index=True, alt="Number of rows per group")
    st.markdown("**Selected rows**")
    st.caption("`series` identifies the group (file:treat). `treat` is 1 for treated, 0 for any comparison group.")
    st.dataframe(df, hide_index=True, height=360, alt="Rows of the selected groups")
    ui.csv_download(df, "Download selected rows (CSV)", "selected_groups.csv", key="dl_table")


def checks() -> None:
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Counts vs NBER-published expectations**")
        exp_rows = []
        for key in ws.selection.ordered_sources:
            src, frame = SOURCES[key], ws.sources[key].frame
            for t, expected in src.expected_counts.items():
                actual = int((frame["treat"] == t).sum())
                exp_rows.append({"file": src.filename, "group": "treated" if t == 1 else "control",
                                 "rows": actual, "published": expected, "match": "✓" if actual == expected else "✗"})
        st.dataframe(pd.DataFrame(exp_rows), hide_index=True, alt="Row counts against published counts")

        st.markdown("**Missing values by group**")
        present = [v for v in ALL_ANALYSIS_VARIABLES if v in df.columns]
        miss = df.groupby("series", sort=False)[present].apply(lambda g: g.isna().sum()).rename(index=ws.labels).T
        st.dataframe(miss, alt="Missing values by group")
        st.caption("Missing values are shown, never imputed. A variable absent from a file is missing for all its rows.")

        st.markdown("**Validation messages**")
        any_issue = False
        for key in ws.selection.ordered_sources:
            for issue in ws.sources[key].report.issues:
                any_issue = True
                {"error": st.error, "warning": st.warning, "info": st.info}[issue.level](f"`{issue.source}`: {issue.message}")
        if not any_issue:
            st.success("No issues found.")
        st.caption(f"Data directory: `{ui.data_dir()}`")

    with right:
        st.markdown("**Data dictionary**")
        st.dataframe(pd.DataFrame([
            {"variable": v.name, "label": v.label, "type": v.kind, "unit": v.unit, "description": v.description}
            for v in VARIABLES.values()
        ]), hide_index=True, alt="Data dictionary")
        st.markdown("**Source files**")
        st.dataframe(pd.DataFrame([
            {"short": s.short, "name": s.name, "type": s.control_source, "file": s.filename, "description": s.description}
            for s in SOURCES.values()
        ]), hide_index=True, alt="Source files")
        st.caption("CPS-SSA: Current Population Survey – Social Security Administration File. "
                   "PSID: Panel Study of Income Dynamics. Reference: https://users.nber.org/~rdehejia/nswdata.html")


@st.fragment
def explorer() -> None:
    """Controls here rerun only this fragment, and only the open tab is computed."""
    names = ["Distributions", "Summary table", "Data & download", "Checks & dictionary"]
    tabs = st.tabs(names, key="exp_tabs", on_change="rerun")
    for tab, render in zip(tabs, (distributions, summary, data_download, checks)):
        if tab.open:
            with tab:
                render()


with ws.main:
    explorer()
    ui.summary_bars(ws)  # dataset info at the bottom of the panel
