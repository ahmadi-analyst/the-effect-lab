from causal_lab.ui.components import render_placeholder

render_placeholder(
    4,
    "Matching Lab",
    "Can matching on observed covariates recover the experimental estimate?",
    [
        "Nearest-neighbor and propensity-score matching with calipers and replacement options.",
        "Inspect matched pairs, common support and post-matching balance.",
        "ATT estimates labelled with their estimand and sample.",
    ],
)
