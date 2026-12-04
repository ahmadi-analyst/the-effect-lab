# Causal Inference Lab: Project Roadmap

## Goal
Build one extensible, local Python application for visually exploring LaLonde (1986), Dehejia and Wahba (1999/2002), and core causal inference methods. Develop incrementally, keeping the same interface, datasets, and shared analysis infrastructure across phases.

## Technology
- **UI:** Streamlit multipage application (`st.navigation`, `st.Page`, session state).
- **Interactive plots:** Plotly; **data:** pandas, NumPy, `pandas.read_stata` for local `.dta` files.
- **Statistics:** SciPy and statsmodels initially; scikit-learn for propensity models, matching, and later regularization; introduce additional packages only when needed.
- **Testing:** pytest; **saved experiments:** JSON or SQLite, added when comparisons become necessary.
- Keep dependencies minimal and pinned in `requirements.txt` or `pyproject.toml`.

## Application layout
- **Persistent sidebar:** page navigation, active dataset/analysis population, and dataset information.
- **Main area:** page title and question; method-specific controls; interactive figures; tables/estimates/diagnostics; concise assumptions and interpretation.
- **Shared comparison page (later):** saved method configurations, estimates, uncertainty, diagnostics, sample definitions, and the appropriate experimental benchmark.
- Use reusable charts, controls, and summary components to maintain a consistent look across pages.

## Separation of responsibilities
- `data/`: raw local datasets (read-only); a loader and dataset registry validate and normalize files and construct selected analysis groups.
- `analysis/`: pure, UI-independent statistical functions returning structured outputs; tests cover calculations and data integrity.
- `visualization/`: Plotly figures built from data or statistical outputs, never performing causal estimation themselves.
- `pages/` and `app.py`: Streamlit UI, navigation, widgets, state management, and explanations.
- `experiments/` (later): persist settings and results with dataset, estimand, sample, assumptions, and method metadata.

## Planned phases
1. **Data explorer and experimental benchmark:** all available dataset choices, descriptive distributions, group balance, and randomized NSW treatment-control difference with uncertainty.
2. **Observational comparison:** compare NSW treated participants with CPS/PSID controls; visualize selection, overlap, and naive differences relative to the matching experimental benchmark.
3. **Regression lab** (implemented; see `03_phase_3_regression_design.md`): two regression approaches for NSW treated vs one CPS/PSID control group, each compared with the selected NSW sample's experimental benchmark.
   - **A. Pooled OLS** (LaLonde-style regression adjustment): one model on treated + observational controls; treatment coefficient with HC3 SEs, optional squared terms and treatment interactions (with an average effect standardized over the treated).
   - **B. Regression-based ATT** (educational extension): outcome model fitted on the observational controls only, used to predict the treated's untreated earnings; ATT with a bootstrap CI.
   - Covariate/specification choices, coefficient tables, residual and overlap/extrapolation diagnostics; no model saving, coefficient plots or specification curves yet.
4. **Matching lab:** nearest-neighbor and propensity-score matching; inspect matches, common support, balance, and ATT estimates.
5. **Weighting lab:** propensity-score estimation, IPW for explicitly chosen estimands, weight diagnostics and balance.
6. **Advanced methods:** doubly robust estimation, sensitivity/specification analysis, LASSO and prediction-versus-causal-inference experiments.
7. **Comparison and reporting:** save/reload experiments, compare compatible estimands and samples, export figures and summary results. The comparison page can be built incrementally starting in Phase 2.

## Rules for incremental implementation
- Build the multipage navigation skeleton first; implement Phase 1 fully; show later pages as clearly marked placeholders.
- Never silently switch between original NSW and D&W experimental samples, or between experimental and observational controls.
- Treat the causal estimand, population, covariates, and assumptions as first-class metadata; do not label different estimands as directly comparable.
- Preserve original raw files. All calculations must be reproducible and all plots based on actual loaded data.
- Keep code modular and testable rather than embedding all logic inside Streamlit pages.
