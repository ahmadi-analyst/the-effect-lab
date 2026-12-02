from causal_lab.ui.components import render_placeholder

render_placeholder(
    2,
    "Observational comparison",
    "What happens when NSW treated participants are compared with CPS/PSID survey controls instead of randomized controls?",
    [
        "Selection: how CPS/PSID comparison groups differ from NSW participants.",
        "Overlap / common support of covariates and (later) propensity scores.",
        "Naive treated-minus-comparison difference shown next to the matching experimental benchmark.",
    ],
)
