"""Causal Inference Lab - Streamlit entry point.

Run from this folder:  uv run streamlit run app.py
"""

import streamlit as st

from causal_lab.ui.components import init_state

st.set_page_config(page_title="Causal Inference Lab", page_icon=":material/biotech:", layout="wide")
init_state()

pages = {
    "Phase 1 · Explore": [
        st.Page("app_pages/data_explorer.py", title="Data Explorer", icon=":material/table_chart:", default=True),
        st.Page("app_pages/balance.py", title="Group Comparison & Balance", icon=":material/balance:"),
        st.Page("app_pages/experimental_benchmark.py", title="Experimental Benchmark", icon=":material/science:"),
    ],
    "Coming later": [
        st.Page("app_pages/future/observational.py", title="Observational Comparison", icon=":material/travel_explore:"),
        st.Page("app_pages/future/regression.py", title="Regression Lab", icon=":material/show_chart:"),
        st.Page("app_pages/future/matching.py", title="Matching Lab", icon=":material/join_inner:"),
        st.Page("app_pages/future/weighting.py", title="Weighting Lab", icon=":material/scale:"),
        st.Page("app_pages/future/advanced.py", title="Advanced Methods", icon=":material/psychology:"),
        st.Page("app_pages/future/comparison.py", title="Compare & Report", icon=":material/compare_arrows:"),
    ],
}

# The sidebar is used only for navigation between labs; dataset selection lives in each lab.
st.navigation(pages, position="sidebar", expanded=True).run()
