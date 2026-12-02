from causal_lab.ui.components import render_placeholder

render_placeholder(
    5,
    "Weighting lab",
    "How does inverse probability weighting change balance and estimates?",
    [
        "Propensity-score model choice and diagnostics.",
        "IPW for explicitly chosen estimands (ATE vs ATT).",
        "Weight distribution, effective sample size and weighted balance.",
    ],
)
