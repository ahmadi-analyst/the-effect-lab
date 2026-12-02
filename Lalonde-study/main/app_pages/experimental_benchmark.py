"""Experimental Benchmark: randomized NSW difference in mean 1978 earnings."""

import json

import pandas as pd
import streamlit as st

from causal_lab.analysis.experimental import LABEL, difference_in_means
from causal_lab.data import EXPERIMENTAL_SOURCES, SOURCES
from causal_lab.data.schema import OUTCOME
from causal_lab.ui import components as ui
from causal_lab.visualization.effects import estimate_figure, group_means_figure


# Left column: sample picker (only experimental files - the benchmark is always treated vs its own
# randomized control). Right panel: controls, results and plots, with sample info at the bottom.
in_workspace = [k for k in st.session_state.get(ui.WS_SOURCES, []) if k in EXPERIMENTAL_SOURCES] or ["nsw"]
left, main = st.columns(ui.LEFT_RATIO, gap="medium")
with left, st.container(border=True, height="stretch"):
    st.markdown("**Experimental samples**")
    st.caption("Each is analyzed separately: its treated group vs its own randomized control.")
    samples = [k for k in EXPERIMENTAL_SOURCES
               if st.checkbox(SOURCES[k].short, value=k in in_workspace, key=f"bench_{k}", help=SOURCES[k].name)]
    st.caption(":material/block: CPS-SSA and PSID are never used here: a treated-minus-survey difference is not an "
               "experimental benchmark. They are compared with it in the Observational lab.")

with main:
    ui.page_header("Experimental benchmark",
                   "What does the randomized NSW experiment say about the program's effect on 1978 earnings?",
                   ":material/science:")
    pal = ui.pal()
    controls = st.container(horizontal=True, vertical_alignment="bottom", gap="medium")
    level = controls.segmented_control("Confidence level", [0.90, 0.95, 0.99], default=0.95, format_func=lambda x: f"{x:.0%}",
                                 key="bench_level", required=True, persist_state="session")
    method_label = controls.segmented_control("Standard error", ["Welch", "Pooled"], default="Welch", key="bench_method",
                                        required=True, persist_state="session",
                                        help="Welch allows unequal group variances (default).")
    show_test = controls.toggle("Show t-test", value=True, key="bench_test", persist_state="session")

    if not samples:
        st.info("Select at least one experimental sample in the panel on the left.", icon=":material/touch_app:")
        st.stop()

    results = {}
    for key in samples:
        data = ui.load(key)
        try:
            results[SOURCES[key].short] = difference_in_means(
                data.group(1)[OUTCOME], data.group(0)[OUTCOME], outcome=OUTCOME, conf_level=level,
                method=method_label.lower())
        except ValueError as exc:
            st.error(f"{SOURCES[key].short}: cannot compute the estimate ({exc}).")
    if not results:
        st.stop()

    pct = f"{level:.0%}"

    def usd(x: float) -> str:
        return f"−${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"

    for name, res in results.items():
        st.markdown(f"**{name}** · mean {OUTCOME} (1978 earnings)")
        m = st.grid(5, min_column_width=125, gap="small")
        m.metric("Treated", f"${res.treated.mean:,.0f}", border=True)
        m.metric("Control", f"${res.control.mean:,.0f}", border=True)
        m.metric("Difference", usd(res.estimate), border=True, help=LABEL)
        m.cell(column_span=2).metric(f"{pct} CI ({method_label})", f"{usd(res.ci_low)} to {usd(res.ci_high)}", border=True)

    panels = st.grid(2, min_column_width=320, gap="medium")  # stacks when the panel is narrow
    with panels.cell():
        ui.show_plot(group_means_figure(results, pal), key="bench_means",
                     alt="Mean 1978 earnings of treated and control groups by sample")
    with panels.cell():
        ui.show_plot(estimate_figure(results, pal), key="bench_est",
                     alt="Difference in mean earnings with confidence interval by sample")
        table = pd.DataFrame({
            name: {"N treated": r.treated.n, "N control": r.control.n, "Mean treated": r.treated.mean,
                   "Mean control": r.control.mean, "Difference": r.estimate, "SE": r.se, "df": r.df,
                   f"{pct} CI low": r.ci_low, f"{pct} CI high": r.ci_high,
                   **({"t": r.t_stat, "p (two-sided)": r.p_value} if show_test else {})}
            for name, r in results.items()
        })
        st.dataframe(table, column_config={c: st.column_config.NumberColumn(format="%.4g") for c in table.columns},
                     alt="Experimental estimates by sample")
        record = [{"sample": name, "design": "experimental", "estimand_label": LABEL,
                   "population": f"{name} experimental sample", **r.as_dict()} for name, r in results.items()]
        st.download_button("Download results (JSON)", json.dumps(record, indent=2, default=float),
                           file_name="benchmark.json", mime="application/json", icon=":material/download:",
                           on_click="ignore", key="dl_bench")

    if len(results) == 2:
        st.caption(":material/info: NSW and D&W are *different* experimental samples (D&W is a subset with 1974 earnings available), "
                "so their estimates differ. Each is valid for its own sample. They are shown together, never pooled.")

    ui.concept_section(
        r"""
    With random assignment, the randomized control group shows what would have happened to the treated group
    without the program, on average. The estimator is

    $$\hat\tau = \bar Y_T - \bar Y_C,\qquad \widehat{SE}_{\text{Welch}} = \sqrt{s_T^2/n_T + s_C^2/n_C}$$

    with a $t$ critical value on Welch–Satterthwaite degrees of freedom (pooled option: equal-variance Student $t$).
    """,
        """
    * Random assignment of the NSW program among eligible applicants (independent of potential outcomes).
    * SUTVA: one person's assignment does not affect another's earnings; one version of treatment.
    * Outcomes observed for the analyzed sample without attrition that differs by treatment group.
    * The analyzed sample preserves randomization. D&W selected their subset on pre-assignment information,
      which is why it remains experimental.
    * The CI relies on approximate normality of the mean difference. Earnings are skewed with many zeros, but
      these sample sizes make the t-approximation reasonable.
    """,
        f"""
    * Randomization justifies a **causal interpretation** for each experimental population: the average effect of
      the program on 1978 earnings for people like those in that sample.
    * Each number is an **{LABEL}**. It is not an observed individual effect.
    * This benchmark is the target that non-experimental methods (later labs) try to recover using CPS-SSA or
      PSID comparison groups in place of the randomized controls.
    """,
    )

    # Sample info at the bottom of the panel.
    st.subheader("Selected samples", anchor=False)
    for name, res in results.items():
        src = next(s for s in SOURCES.values() if s.short == name)
        with st.container(border=True, gap="small"):
            st.markdown(f"**{name}** · {src.name}")
            with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
                st.markdown(f"**n = {res.treated.n + res.control.n:,}** ({res.treated.n:,} treated + "
                            f"{res.control.n:,} control)", width="content")
                st.badge(src.control_source, color="green", icon=":material/science:")
