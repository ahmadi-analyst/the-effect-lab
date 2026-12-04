"""Observational comparison (Phase 2): NSW treated vs CPS-SSA/PSID controls, next to the experimental benchmark.

Layout: left column = sample selection (section 1); right panel = treatment-effect comparison (2),
distribution and covariate exploration (3), results table and interpretation (4).
No adjustment of any kind happens here; later phases try to close the gap shown on this page.
"""

import streamlit as st

from causal_lab.analysis import descriptives as desc
from causal_lab.analysis.balance import balance_table
from causal_lab.analysis.observational import DISCREPANCY_LABEL, UNADJUSTED_LABEL, unadjusted_comparisons
from causal_lab.data import (
    EXPERIMENTAL_SOURCES, OBSERVATIONAL_SOURCES, SOURCES, assemble, make_observational_design, series_availability,
)
from causal_lab.data.published import BENCHMARK, published_for
from causal_lab.data.schema import BASELINE_COVARIATES, BINARY_COVARIATES, OUTCOME, VARIABLES, is_binary
from causal_lab.ui import components as ui
from causal_lab.visualization import distributions as viz
from causal_lab.visualization.balance import love_plot
from causal_lab.visualization.observational import comparison_figure
from causal_lab.visualization.theme import CATEGORICAL_DARK, CATEGORICAL_LIGHT, SeriesStyle

MAX_CHART_GROUPS = len(CATEGORICAL_LIGHT)  # one validated color per overlaid group, never cycled
PLOT_TYPES = ["Histogram", "Density", "ECDF", "Box"]


def usd(x: float) -> str:
    return f"−${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


# ------------------------------------------------------------- 1 · sample selection (left column)
# First visit: start from the experimental/observational files chosen in the Phase 1 labs.
in_workspace = st.session_state.get(ui.WS_SOURCES, [])
default_exp = next((k for k in in_workspace if k in EXPERIMENTAL_SOURCES), "nsw")
default_obs = [k for k in in_workspace if k in OBSERVATIONAL_SOURCES] or ["cps", "psid"]

left, main = st.columns(ui.LEFT_RATIO, gap="medium")
with left, st.container(border=True, height="stretch", gap="xsmall"):
    st.markdown("**Samples**")
    st.caption(":material/science: Experimental sample")
    experimental = st.radio(
        "Experimental sample", list(EXPERIMENTAL_SOURCES), index=list(EXPERIMENTAL_SOURCES).index(default_exp),
        format_func=lambda k: SOURCES[k].short, key="obs_exp", persist_state="session", label_visibility="collapsed",
        captions=["LaLonde 1986 · no re74", "Dehejia & Wahba"],
        help="Its treated group is compared with every control group. Its own randomized control gives the benchmark.",
    )
    chosen_obs = []
    for row in ui.OBS_ROWS:
        family = "CPS-SSA" if row[0].startswith("cps") else "PSID"
        st.caption(f":material/travel_explore: Observational controls · {family}")
        for key in row:
            if st.checkbox(SOURCES[key].short, value=key in default_obs, key=f"obs_ds_{key}", persist_state="session",
                           help=f"{SOURCES[key].name}. {SOURCES[key].description}"):
                chosen_obs.append(key)
    st.caption(":material/block: Each observational file is its own comparison group. Files are never pooled, and the "
               "randomized control never enters an observational estimate.")

design = make_observational_design(experimental, chosen_obs)
exp_src = SOURCES[experimental]
treated, control = design.treated, design.benchmark_control
labels = {treated.id: f"{exp_src.short} treated", control.id: f"{exp_src.short} randomized control",
          **{s.id: s.file.short for s in design.comparisons}}

with main:
    ui.page_header(
        "Observational comparison",
        "What happens to the estimated effect of NSW job training when the randomized controls are replaced by "
        "CPS-SSA or PSID survey respondents, with no adjustment?",
        ":material/travel_explore:",
    )
    sources = {k: ui.load(k) for k in design.sources}
    specs = design.series()
    df = assemble(sources, specs)
    df["series_label"] = df["series"].map(labels)
    cache_key = ("observational", *(s.id for s in specs), *ui.data_stamps(design.sources))
    n_of = df["series"].value_counts().to_dict()

    # Who is compared with whom, with design types kept visibly apart.
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.badge(f"Treated: {labels[treated.id]} · n = {n_of.get(treated.id, 0):,}", color="blue",
                 icon=":material/person:")
        st.badge(f"Benchmark: {labels[control.id]} · n = {n_of.get(control.id, 0):,}", color="green",
                 icon=":material/science:")
        for s in design.comparisons:
            st.badge(f"{labels[s.id]} · n = {n_of.get(s.id, 0):,}", color="orange", icon=":material/travel_explore:")
    if not design.comparisons:
        st.info("Select at least one CPS-SSA or PSID comparison group on the left. Only the experimental benchmark "
                "is shown until then.", icon=":material/touch_app:")

    # ------------------------------------------------------------- 2 · treatment-effect comparison
    st.subheader("Treatment-effect comparison", anchor=False)
    controls = st.container(horizontal=True, vertical_alignment="bottom", gap="medium")
    level = controls.segmented_control("Confidence level", [0.90, 0.95, 0.99], default=0.95, key="obs_level",
                                       format_func=lambda x: f"{x:.0%}", required=True, persist_state="session")
    method_label = controls.segmented_control(
        "Standard error", ["Welch", "Pooled"], default="Welch", key="obs_method", required=True, persist_state="session",
        help="Welch allows unequal group variances (default, as on the Experimental benchmark page). LaLonde's "
             "published standard errors match the pooled (equal-variance) formula.")
    method = method_label.lower()

    @st.cache_data(show_spinner=False, max_entries=64)
    def compare(_df, key, comparisons, names, conf_level, se_method):
        # Cached by data identity + settings; visual controls below never recompute it.
        return unadjusted_comparisons(_df, treated=treated.id, benchmark=control.id, comparisons=dict(comparisons),
                                      labels=dict(names), outcome=OUTCOME, conf_level=conf_level, method=se_method)

    obs_items = tuple((s.id, labels[s.id]) for s in design.comparisons)
    try:
        cmp = compare(df, cache_key, obs_items, tuple(labels.items()), level, method)
    except ValueError as exc:
        st.error(f"The experimental benchmark cannot be computed for {exp_src.short}: {exc}", icon=":material/error:")
        st.stop()
    for gid, reason in cmp.skipped.items():
        st.warning(f"{labels[gid]} is left out of the estimates: {reason}", icon=":material/block:")

    bench = cmp.benchmark.result
    pct = f"{level:.0%}"
    m = st.grid(4, min_column_width=200, gap="small")
    m.metric("Experimental benchmark", usd(bench.estimate), border=True,
             help=f"{labels[treated.id]} − {labels[control.id]}: {cmp.benchmark.estimand_label}. "
                  f"{pct} CI {usd(bench.ci_low)} to {usd(bench.ci_high)}.")
    for row in cmp.observational:
        m.metric(f"vs {row.label}", usd(row.result.estimate), f"{usd(row.discrepancy)} vs benchmark",
                 delta_color="off", delta_arrow="off", border=True,
                 help=f"{UNADJUSTED_LABEL}. {pct} CI {usd(row.result.ci_low)} to {usd(row.result.ci_high)}. "
                      f"The second line is the {DISCREPANCY_LABEL}.")

    pal = ui.pal()
    ui.show_plot(comparison_figure(cmp, pal), key="obs_forest",
                 alt=f"Experimental benchmark and unadjusted observational estimates with {pct} confidence intervals")
    sub = exp_src.short.replace("&", r"\&")  # "NSW" or "D\&W" as a LaTeX subscript
    f_exp, f_obs = st.columns(2, gap="medium")
    with f_exp:
        st.markdown("**1 · Experimental ATE estimate** (blue diamond)")
        st.latex(rf"\widehat{{\tau}}_{{EXP}} = \overline{{Y}}_{{\text{{{sub}}},T}} - \overline{{Y}}_{{\text{{{sub}}},C}}")
        st.caption(f"Difference in average 1978 earnings between the randomly assigned {exp_src.short} treatment and "
                   "control groups. Because of randomization, this provides a credible estimate of the Average "
                   "Treatment Effect (ATE) in the experimental population and serves as our causal benchmark.")
    with f_obs:
        st.markdown("**2 · Unadjusted observational difference** (orange dots)")
        st.latex(rf"\widehat{{\Delta}}_{{OBS}} = \overline{{Y}}_{{\text{{{sub}}},T}} - \overline{{Y}}_{{OBS,C}}")
        st.caption(f"Difference in average 1978 earnings between {exp_src.short} treated participants and a selected "
                   "observational comparison group (CPS or PSID). Because treatment assignment was not randomized "
                   "across these groups, this difference may reflect selection bias rather than the causal effect "
                   "of training.")
    with st.expander("Benchmark discrepancy", icon=":material/functions:"):
        st.latex(r"\widehat{D} = \widehat{\Delta}_{OBS} - \widehat{\tau}_{EXP}")
        st.caption("Measures how far the unadjusted observational estimate deviates from the experimental benchmark. "
                   "Larger absolute differences indicate greater disagreement, but do not directly measure the true "
                   "statistical bias of the estimator.")
    st.caption(r"**Notation:** $Y$ denotes 1978 earnings, $T$ denotes treated participants, $C$ denotes controls, "
               r"and $OBS$ denotes the selected CPS/PSID comparison sample.")
    if cmp.observational:
        big = max(cmp.observational, key=lambda r: r.result.control.n)
        half = (big.result.ci_high - big.result.ci_low) / 2
        st.caption(
            f":material/data_thresholding: **More data is not less bias.** {big.label} has "
            f"{big.result.control.n:,} people, so its {pct} CI is only ±{usd(half)} wide, yet its estimate is "
            f"{usd(abs(big.discrepancy))} {'below' if big.discrepancy < 0 else 'above'} the benchmark. A larger sample "
            "shrinks sampling error, not the systematic difference between who joins NSW and who answers a survey.")

    # ------------------------------------------------------------- 3 · distributions and covariates
    st.subheader("Distributions and covariates", anchor=False)

    def chart_styles(ids: list[str]) -> list[SeriesStyle]:
        colors = CATEGORICAL_DARK if ui.is_dark() else CATEGORICAL_LIGHT
        return [SeriesStyle(i, labels[i], colors[n], dashed=i != treated.id) for n, i in enumerate(ids)]

    def plot_variable(variable: str, styles: list[SeriesStyle], prefix: str) -> None:
        """Overlaid chart and summary table for one variable; groups without the variable are left out."""
        meta, binary = VARIABLES[variable], is_binary(variable)
        has = series_availability(df, [s for s in specs if s.id in {st_.id for st_ in styles}], variable)
        if not has.get(treated.id, False):
            st.warning(f"`{variable}` is not recorded in the {exp_src.short} file, so its treated and randomized "
                       f"control groups cannot be compared on it. Nothing is imputed. Select D&W to compare `re74`.",
                       icon=":material/block:")
            return
        shown = [s for s in styles if has.get(s.id)]
        missing = [s.label for s in styles if not has.get(s.id)]
        if missing:
            st.caption(f":material/block: `{variable}` is not measured for {', '.join(missing)}; left out (not imputed).")
        alt = f"{meta.label} by group: {', '.join(s.label for s in shown)}"
        if binary:
            counts = desc.binary_counts(df, variable, {s.id: s.label for s in shown})
            ui.show_plot(viz.binary_figure(counts, shown, pal, label=meta.label), key=f"{prefix}_bin", alt=alt)
        else:
            row = st.container(horizontal=True, vertical_alignment="bottom", gap="medium")
            plot = row.segmented_control("Plot", PLOT_TYPES, default="ECDF",
                                         key=f"{prefix}_plot", required=True, persist_state="session")
            if plot == "Histogram":
                bins = row.slider("Bins", 5, 100, 40, key=f"{prefix}_bins", width=170, persist_state="session")
                norm = row.segmented_control("Y axis", ["percent", "count"], default="percent", required=True,
                                             format_func=str.capitalize, key=f"{prefix}_norm", persist_state="session",
                                             help="Percent of each group, so groups of very different size compare.")
            scale = "linear"
            if meta.is_earnings and row.segmented_control(
                    "Scale", ["Dollars", "log10(1 + $)"], default="Dollars", required=True, key=f"{prefix}_scale",
                    persist_state="session",
                    help="Earnings are very skewed with many zeros. log10(1 + earnings) spreads out low values and "
                         "keeps every $0 at the axis origin, so no one is dropped.") != "Dollars":
                scale = "log1p"
            fmt = ",.0f" if meta.is_earnings else ",.1f"
            axis_title = meta.label + (" (1982 USD)" if meta.is_earnings else f" ({meta.unit})" if meta.unit else "")
            if plot == "Histogram":
                fig = viz.histogram_figure(df, variable, shown, pal, axis_title=axis_title, bins=bins, norm=norm,
                                           scale=scale, value_format=fmt)
            elif plot == "Density":
                fig, skipped = ui.cached_density(df, cache_key, variable, shown, pal, axis_title, scale)
                if skipped:
                    st.caption(f"Density not estimable for: {', '.join(skipped)}.")
            elif plot == "ECDF":
                fig = viz.ecdf_figure(df, variable, shown, pal, axis_title=axis_title, scale=scale, value_format=fmt)
            else:
                fig = viz.box_violin_figure(df, variable, shown, pal, axis_title=axis_title, kind="box", scale=scale)
            ui.show_plot(fig, key=f"{prefix}_fig", alt=f"{plot} of {alt}")

        if meta.is_earnings:
            # CPS-SSA earnings come from Social Security records, capped at the taxable maximum.
            capped = []
            for s in shown:
                x = df.loc[df["series"] == s.id, variable].dropna()
                share = float((x == x.max()).mean()) if len(x) else 0.0
                if share > 0.01:
                    capped.append(f"{s.label} {share:.0%}")
            if capped:
                st.caption(f":material/vertical_align_top: **Top-coded values.** Share of people exactly at their "
                           f"group's maximum: {', '.join(capped)} (CPS-SSA earnings are capped at about $25,000, the "
                           "Social Security taxable maximum). The vertical jump in the ECDF is this cap; it pulls "
                           "CPS-SSA means down.")

        summ = desc.summary_by_group(df, variable, binary, {s.id: s.label for s in shown}).drop(columns="group_id")
        if meta.is_earnings:
            summ[["mean", "sd", "q1", "median", "q3"]] = summ[["mean", "sd", "q1", "median", "q3"]].round(0)
        if binary:
            st.dataframe(summ[["group", "n", "proportion"]], hide_index=True, alt=f"Share with {variable} = 1 by group",
                         column_config={"proportion": st.column_config.NumberColumn(f"share {variable} = 1",
                                                                                     format="percent")})
        else:
            cols = ["group", "n", "mean", "sd", "q1", "median", "q3"] + (["share_zero"] if meta.is_earnings else [])
            st.dataframe(summ[cols], hide_index=True, alt=f"Summary of {variable} by group", column_config={
                c: st.column_config.NumberColumn(format="localized" if meta.is_earnings else "%.3g")
                for c in ("mean", "sd", "q1", "median", "q3")} | {
                "share_zero": st.column_config.NumberColumn("share $0", format="percent")})

    def earnings_tab(styles: list[SeriesStyle]) -> None:
        st.caption(f"**{ui.var_label(OUTCOME)}**: {VARIABLES[OUTCOME].description} Many people earned $0, and a few "
                   "earned a lot. The ECDF shows the $0 share exactly as the height of the first step.")
        plot_variable(OUTCOME, styles, "obs_re78")

    def covariates_tab(styles: list[SeriesStyle]) -> None:
        variable = st.selectbox("Pre-treatment covariate", list(BASELINE_COVARIATES), format_func=ui.var_label,
                                key="obs_cov", width=260, persist_state="session")
        st.caption(f"**{ui.var_label(variable)}**: {VARIABLES[variable].description}")
        plot_variable(variable, styles, "obs_cov")

    def balance_tab(styles: list[SeriesStyle]) -> None:
        ref_choice = st.segmented_control(
            "Reference group", ["treated", "control"], default="treated", required=True, key="obs_bal_ref",
            format_func=lambda r: labels[treated.id] if r == "treated" else f"{labels[control.id]} (descriptive)",
            persist_state="session",
            help="Treated: how far each comparison group is from the people who took part. Randomized control: "
                 "a purely descriptive check of how survey respondents differ from randomized non-participants.")
        reference = treated.id if ref_choice == "treated" else control.id
        cmp_styles = [s for s in styles if s.id not in (reference, treated.id)]
        if not cmp_styles:
            st.info("Add a CPS-SSA or PSID group to the charts above to compare it with the randomized control.",
                    icon=":material/touch_app:")
            return
        comparisons = {s.id: s.label for s in cmp_styles}
        bal = balance_table(df, BASELINE_COVARIATES, BINARY_COVARIATES, reference=reference, comparisons=comparisons)
        fig = love_plot(bal, cmp_styles, pal, labels={v: VARIABLES[v].label for v in BASELINE_COVARIATES},
                        reference_label=labels[reference], threshold=0.1)
        ui.show_plot(fig, key="obs_love", alt=f"Standardized mean differences versus {labels[reference]}")
        if (bal["flag"] == "not measured in one group").any():
            st.caption(f":material/block: No SMD for `re74`: the {exp_src.short} file does not record it.")
        wide = bal.pivot(index="variable", columns="comparison", values="smd").reindex(
            index=list(BASELINE_COVARIATES), columns=list(comparisons.values())).dropna(how="all")
        st.dataframe(wide.rename(index=ui.var_label), alt=f"SMD versus {labels[reference]}",
                     column_config={c: st.column_config.NumberColumn(format="%+.3f") for c in wide.columns})
        if ref_choice == "treated":
            st.caption(
                ":material/info: SMD = (reference mean − comparison mean) / pooled SD; the band marks |SMD| ≤ 0.1, a "
                "rule of thumb. The randomized control sits close to zero by design; the full CPS-SSA-1 and PSID-1 "
                "samples are far off on age, race, marriage and prior earnings. **Similar observed covariates would still not make a group "
                "exchangeable**: motivation, health or local labor markets are unobserved and can differ too.")
        else:
            st.caption(":material/info: This compares control groups with each other. It describes how the samples "
                       "differ and is **not** a treatment-effect estimate.")

    @st.fragment
    def explore() -> None:
        """Visual controls rerun only this fragment; the estimates above are not recomputed."""
        candidates = [control.id, *(s.id for s in design.comparisons)]
        picked = st.pills(
            f"Groups in charts (with {labels[treated.id]}, up to {MAX_CHART_GROUPS - 1})", candidates,
            default=candidates[:3], selection_mode="multi", format_func=lambda i: labels[i],
            key=f"obs_show_{experimental}_{'-'.join(chosen_obs)}",
            help="Overlaying many groups gets hard to read; pick the ones to compare.")
        ids = [treated.id, *(i for i in candidates if i in picked)]
        if len(ids) > MAX_CHART_GROUPS:
            st.caption(f":material/block: Showing the first {MAX_CHART_GROUPS - 1} selected groups.")
            ids = ids[:MAX_CHART_GROUPS]
        styles = chart_styles(ids)
        tabs = st.tabs(["1978 earnings", "Covariates", "Covariate balance (SMD)"], key="obs_tabs", on_change="rerun")
        for tab, render in zip(tabs, (earnings_tab, covariates_tab, balance_tab)):
            if tab.open:
                with tab:
                    render(styles)

    explore()

    # ------------------------------------------------------------- 4 · results and interpretation
    st.subheader("Statistical results and interpretation", anchor=False)
    table = cmp.to_frame()
    table.insert(0, "experimental_sample", exp_src.name)
    shown_cols = {
        "comparison_group": st.column_config.TextColumn("Comparison group", pinned=True),
        "design": st.column_config.TextColumn("Design"),
        "treated_n": st.column_config.NumberColumn("Treated N", format="%d"),
        "control_n": st.column_config.NumberColumn("Control N", format="%d"),
        "mean_treated": st.column_config.NumberColumn("Mean treated", format="dollar"),
        "mean_control": st.column_config.NumberColumn("Mean control", format="dollar"),
        "sd_treated": st.column_config.NumberColumn("SD treated", format="dollar"),
        "sd_control": st.column_config.NumberColumn("SD control", format="dollar"),
        "difference": st.column_config.NumberColumn("Estimated difference", format="dollar"),
        "se": st.column_config.NumberColumn(f"SE ({method_label})", format="dollar"),
        f"ci_low_{pct}": st.column_config.NumberColumn(f"{pct} CI low", format="dollar"),
        f"ci_high_{pct}": st.column_config.NumberColumn(f"{pct} CI high", format="dollar"),
        "discrepancy": st.column_config.NumberColumn("Discrepancy from benchmark", format="dollar",
                                                     help="Unadjusted estimate − experimental benchmark "
                                                          "(= randomized control mean − this group's mean)."),
        f"discrepancy_ci_low_{pct}": st.column_config.NumberColumn(f"Discrepancy {pct} CI low", format="dollar"),
        f"discrepancy_ci_high_{pct}": st.column_config.NumberColumn(f"Discrepancy {pct} CI high", format="dollar"),
    }
    st.caption(f"Treated group in every row: **{labels[treated.id]}** ({exp_src.name}). Outcome: 1978 earnings "
               "(1982 USD). The first row is the experimental benchmark; the rest are unadjusted. Click a column "
               "header to sort.")
    st.dataframe(table, hide_index=True, column_order=list(shown_cols), column_config=shown_cols,
                 alt="Experimental benchmark and unadjusted observational estimates")
    ui.csv_download(table, "Download results (CSV)", f"observational_comparison_{experimental}.csv", key="dl_obs")

    with st.expander("Check against published results", icon=":material/menu_book:"):
        published = published_for(experimental)

        @st.cache_data(show_spinner=False, max_entries=16)
        def both_methods(_df, key, comparisons, names):
            return {m: unadjusted_comparisons(_df, treated=treated.id, benchmark=control.id,
                                              comparisons=dict(comparisons), labels=dict(names), outcome=OUTCOME,
                                              method=m) for m in ("pooled", "welch")}

        all_obs = make_observational_design(experimental, OBSERVATIONAL_SOURCES)
        all_sources = {k: ui.load(k) for k in all_obs.sources}
        all_df = assemble(all_sources, all_obs.series())
        all_key = ("published", experimental, *ui.data_stamps(all_obs.sources))
        res = both_methods(all_df, all_key, tuple((s.id, s.file.short) for s in all_obs.comparisons),
                           ((treated.id, labels[treated.id]), (control.id, labels[control.id])))
        rows = []
        for i, (p_row, w_row) in enumerate(zip(res["pooled"].rows, res["welch"].rows)):
            key = BENCHMARK if i == 0 else p_row.id.split(":")[0]
            pub = published.get(key)
            if pub is None:
                continue
            rows.append({"comparison": labels[control.id] if i == 0 else p_row.label, "published": pub.estimate,
                         "published SE": pub.se, "this app": p_row.result.estimate,
                         "pooled SE": p_row.result.se, "Welch SE": w_row.result.se,
                         "app − published": p_row.result.estimate - pub.estimate,
                         "source": pub.citation, "note": pub.note})
        st.caption(f"Unadjusted 1978-earnings differences for {exp_src.short} treated, all in 1982 dollars. "
                   "The input data are never changed to match the papers.")
        st.dataframe(rows, hide_index=True, alt="Published versus reproduced estimates", column_config={
            c: st.column_config.NumberColumn(format="%.0f")
            for c in ("published", "published SE", "this app", "pooled SE", "Welch SE", "app − published")})
        if experimental == "nsw":
            st.caption("All rows except CPS-SSA-2 and CPS-SSA-3 reproduce LaLonde's estimates to the dollar, and the "
                       "pooled SEs match his standard errors (benchmark: 472 vs 476). CPS-SSA-2/3 differ because the "
                       "NBER files are close to, not identical with, LaLonde's subsets.")
        else:
            st.caption("D&W (2002) report only the full CPS and PSID for this sample. Estimates match to the dollar; "
                       "their benchmark SE matches the pooled formula and their CPS/PSID SEs match Welch.")

    ui.concept_section(
        r"""
For the chosen experimental sample, with treated group $T$, randomized control $C$ and an observational
control file $O$:

$$\hat\tau_{\text{exp}} = \bar Y_T - \bar Y_C \qquad \hat\Delta_O = \bar Y_T - \bar Y_O$$

$$\text{benchmark discrepancy} = \hat\Delta_O - \hat\tau_{\text{exp}} = \bar Y_C - \bar Y_O$$

The treated mean cancels, so the discrepancy is just how much more (or less) the survey group earned than the
randomized control in 1978. Because $C$ and $O$ are independent samples it has its own SE
$\sqrt{s_C^2/n_C + s_O^2/n_O}$ (Welch) and CI. All SEs and CIs use the same `difference_in_means` function as
the Experimental benchmark page (Welch by default, pooled optional, $t$ critical values).
""",
        """
* **Benchmark:** random assignment within the NSW sample, SUTVA, no differential attrition (as on the
  Experimental benchmark page).
* **Unadjusted observational estimate as a causal effect** would need the survey group to have the same 1978
  earnings as the treated would have had without NSW: *no selection*. NSW enrolled disadvantaged men with weak
  labor-market histories; CPS-SSA and PSID are broad national samples. That assumption is clearly false here.
* Earnings are in **1982 US dollars** in every file, so the units match. The CPS-SSA-2/3 and PSID-2/3 files are
  the NBER versions of LaLonde's subsets, close to but not always the same as his.
* NSW (LaLonde) and D&W are **different experimental samples**: D&W keeps only people whose 1974 earnings could
  be measured. Each has its own randomized control and therefore its own benchmark ($886 vs $1,794). Comparing
  D&W treated with an NSW benchmark, or the reverse, would mix two populations, so the page never does it.
""",
        """
* **Why the randomized control is credible:** chance alone decided who got training, so the controls show what
  the treated would have earned without it, up to sampling error.
* **Why CPS/PSID people are not comparable:** they were not NSW applicants. The full CPS-SSA-1 and PSID-1
  samples are older, more often married, less often Black, and earned far more before 1976 (see the SMD tab).
  The narrower subsets (CPS-SSA-3, PSID-3) are closer, but still not randomized.
* **Why the gaps are large:** an unadjusted difference = program effect + selection difference. With the full
  survey samples the selection difference is many times the program effect: PSID-1 gives about −$15,000
  against a benchmark of about +$900 to +$1,800. Narrower subsets shrink the gap but do not remove it.
* **More observations do not remove selection bias:** CPS-SSA-1 has ~16,000 people and a tight CI around an
  estimate thousands of dollars from the benchmark. Precision is not accuracy.
* **Similar covariates are not exchangeability:** even a group that matched on every observed covariate could
  differ on unobserved ones. Later labs (regression, matching, weighting) adjust for observed covariates and are
  judged against this benchmark.
""",
    )
