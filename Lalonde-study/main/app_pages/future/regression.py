from causal_lab.ui.components import render_placeholder

render_placeholder(
    3,
    "Regression lab",
    "How much does the treatment coefficient depend on which covariates and functional forms we choose?",
    [
        "Choose covariate sets and specifications (levels, logs, squares, interactions).",
        "Treatment coefficient with uncertainty across specifications.",
        "Model dependence relative to the experimental benchmark.",
    ],
)
