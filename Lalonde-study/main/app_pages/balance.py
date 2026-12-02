"""Group Comparison & Balance: SMDs of every selected group against one reference group."""

import streamlit as st

from causal_lab.analysis.balance import balance_table
from causal_lab.data.schema import BASELINE_COVARIATES, BINARY_COVARIATES, VARIABLES
from causal_lab.ui import components as ui
from causal_lab.visualization.balance import love_plot

ws = ui.workspace("balance", "Group comparison & balance",
                  "How similar are the selected groups on pre-treatment covariates?", ":material/balance:", min_series=2)


@st.fragment
def balance() -> None:
    """Controls here rerun only this fragment, not the dataset loading."""
    pal = ui.pal()

    ids = [s.id for s in ws.specs]
    labels_by_id = ws.labels
    default_ref = next((s.id for s in ws.specs if s.is_treated), ids[0])
    with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
        reference = st.selectbox("Reference group", ids, index=ids.index(default_ref), format_func=lambda i: labels_by_id[i],
                                 key="bal_ref", width=170, persist_state="session",
                                 help="Every other selected group is compared with this one. Usually a treated group.")
        scale = st.segmented_control("SMD shown as", ["Signed", "Absolute"], default="Signed", key="bal_abs",
                                     required=True, persist_state="session")
        threshold = st.segmented_control("Reference band", [0.05, 0.1, 0.2, 0.25], default=0.1, key="bal_thr",
                                         required=True, persist_state="session",
                                         help="A common rule of thumb flags |SMD| > 0.1. It is a convention, not a test.")
        with st.popover("Covariates", icon=":material/tune:"):
            picked = st.pills("Covariates", list(BASELINE_COVARIATES), default=list(BASELINE_COVARIATES),
                              selection_mode="multi", format_func=ui.var_label, key="bal_vars", persist_state="session")
    selected = [v for v in BASELINE_COVARIATES if v in picked]  # fixed order, whatever the click order
    if not selected:
        st.warning("Select at least one covariate.")
        return

    comparisons = {s.id: s.label for s in ws.specs if s.id != reference}
    bal = balance_table(ws.data, selected, BINARY_COVARIATES, reference=reference, comparisons=comparisons)
    ref_label = ws.labels[reference]

    not_measured = bal[bal["flag"] == "not measured in one group"]
    if len(not_measured):
        pairs = "; ".join(f"`{r.variable}` for {r.comparison}" for r in not_measured.itertuples())
        st.caption(f":material/info: No SMD where a covariate is not measured in both groups: {pairs}. "
                   + ("The original NSW file has no `re74`." if "re74" in set(not_measured["variable"]) else ""))

    panels = st.grid(2, min_column_width=320, gap="medium")  # stacks when the panel is narrow
    with panels.cell():
        fig = love_plot(bal, [ws.style(i) for i in comparisons], pal, labels={v: VARIABLES[v].label for v in selected},
                        reference_label=ref_label, threshold=threshold, absolute=(scale == "Absolute"))
        ui.show_plot(fig, key="bal_fig",
                     alt=f"Standardized mean differences of each covariate versus {ref_label}")
    with panels.cell():
        st.markdown(f"**Covariates with |SMD| > {threshold}** vs {ref_label}")
        cards = st.columns(len(comparisons))
        for col, (gid, label) in zip(cards, comparisons.items()):
            sub = bal[bal["comparison_id"] == gid]
            col.metric(label, f"{int((sub['abs_smd'] > threshold).sum())}/{int(sub['smd'].notna().sum())}", border=True,
                       help=f"Covariates with |SMD| > {threshold}, out of those measured in both groups.")
        wide = bal.pivot(index="variable", columns="comparison", values="smd").reindex(
            index=selected, columns=list(comparisons.values())).dropna(how="all")  # same rows as the plot
        st.markdown(f"**SMD vs {ref_label}**")
        st.dataframe(wide.rename(index=ui.var_label), column_config={
            c: st.column_config.NumberColumn(format="%+.3f") for c in wide.columns},
            alt="SMD of each covariate by comparison group")
        with st.expander("Means, variance ratios and notes"):
            detail = bal[["comparison", "variable", "mean_ref", "mean_cmp", "diff", "smd", "variance_ratio", "flag"]]
            st.dataframe(detail.rename(columns={"mean_ref": ref_label, "mean_cmp": "comparison mean"}), hide_index=True,
                         column_config={ref_label: st.column_config.NumberColumn(format="%.4g"),
                                        "comparison mean": st.column_config.NumberColumn(format="%.4g"),
                                        "diff": st.column_config.NumberColumn(format="%.4g"),
                                        "smd": st.column_config.NumberColumn("SMD", format="%+.3f"),
                                        "variance_ratio": st.column_config.NumberColumn("var. ratio", format="%.2f"),
                                        "flag": st.column_config.TextColumn("note")},
                         alt="Means, variance ratios and notes by covariate")
        ui.csv_download(bal, "Download balance table (CSV)", "balance_selected_groups.csv", key="dl_bal")

    ui.concept_section(
        r"""
    **Standardized mean difference** of covariate $X$ between the reference group $R$ and a comparison group $C$:

    $$\text{SMD} = \frac{\bar X_R - \bar X_C}{\sqrt{(s_R^2 + s_C^2)/2}}$$

    * Continuous: $s^2$ is the within-group sample variance ($n-1$ denominator).
    * Binary: $s^2 = p(1-p)$ within each group.
    * The denominator is the **pooled pre-analysis SD** of the two groups being compared (unweighted, unmatched).
      Later matching and weighting pages will reuse it so balance before and after is on one scale.

    Unlike a t-statistic, the SMD does not grow with sample size. It measures the size of a difference, not its
    statistical significance.
    """,
        """
    None for computing the SMD. It is purely descriptive.

    Reading it as evidence about comparability assumes each covariate is measured the same way in both groups.
    Pairs where a covariate is missing for one group (e.g. `re74` in the original NSW) are left out.
    """,
        f"""
    * An SMD is **not a causal effect**. It describes how two groups differ *before* treatment.
    * **Treated vs its own randomized control:** randomization balances covariates *in expectation*. Small chance
      imbalances are normal and do not show that randomization failed. Good balance does not *prove* randomization.
    * **Treated vs CPS-SSA / PSID:** large SMDs show selection on observed traits. Balance on observed covariates
      can never rule out differences in **unobserved** ones (motivation, health, local labor markets…).
    * Try reference = *NSW treated* with *NSW control* and *PSID-1* selected to see experimental and observational
      comparison groups side by side.
    * The {threshold} band is a rule of thumb for spotting large differences, not a significance test.
    """,
    )


with ws.main:
    balance()
    ui.summary_bars(ws)  # dataset info at the bottom of the panel
