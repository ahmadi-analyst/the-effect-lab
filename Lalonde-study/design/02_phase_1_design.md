# Phase 1: Dataset Explorer and Experimental Benchmark

## Objective
Implement the first usable version of **Causal Inference Lab**, a local Streamlit app. The user can select any LaLonde/Dehejia-Wahba dataset configuration, explore distributions of pretreatment covariates and earnings, compare treatment/control groups, and estimate the unadjusted experimental NSW treatment-control difference. **Do not implement regression adjustment, matching, propensity scores, or IPW yet.**

## Inputs and dataset choices
Read local Stata `.dta` files, with the data directory configurable (default `./data/raw`). Provide these explicit dataset choices:

| App selection | Treatment observations | Comparison observations | Files |
|---|---|---|---|
| Original NSW (experimental) | Original NSW treated | Original NSW randomized controls | `nsw.dta` |
| D&W NSW (experimental) | D&W NSW treated | D&W NSW randomized controls | `nsw_dw.dta` |
| NSW + CPS | Original NSW treated | CPS observational controls | `nsw.dta` + `cps_controls.dta` |
| NSW + CPS2 | Original NSW treated | CPS2 observational controls | `nsw.dta` + `cps_controls2.dta` |
| NSW + CPS3 | Original NSW treated | CPS3 observational controls | `nsw.dta` + `cps_controls3.dta` |
| NSW + PSID | Original NSW treated | PSID observational controls | `nsw.dta` + `psid_controls.dta` |
| NSW + PSID2 | Original NSW treated | PSID2 observational controls | `nsw.dta` + `psid_controls2.dta` |
| NSW + PSID3 | Original NSW treated | PSID3 observational controls | `nsw.dta` + `psid_controls3.dta` |

**Dataset semantics:** For observational combinations, use only `treat == 1` from `nsw.dta`, append the selected observational comparison file as `treat == 0`, and identify its source in a new `group_source` column. Do not include original NSW experimental controls in these combinations. `D&W NSW` is a *separate experimental subset*, not a replacement name for the original NSW. Do not silently add D&W treated to observational combinations. Design the registry so future configurations with D&W treated can be introduced explicitly.

**Important variable limitation:** Original NSW lacks `re74`; D&W NSW and observational controls include it. In NSW + CPS/PSID combinations, do **not** interpret the observational controls' `re74` as comparable to original NSW treated: disable group-comparison views for `re74` with an explanatory note. Other missing variables must be identified rather than imputed.

## Data model and validation
Normalize column names (for example `treat`, `age`, `educ`, `black`, `hisp`, `married`, `nodegree`, `re74`, `re75`, `re78`) based on actual file schemas. Classify covariates as continuous (`age`, `educ`, `re74`, `re75`) or binary (`black`, `hisp`, `married`, `nodegree`). `re78` is the post-treatment outcome, **not a baseline covariate**.

- Preserve source labels: experimental treated, experimental control, CPS/PSID observational control.
- Validate file presence, required variables, `treat` values, data types, and duplicate/overlapping records when feasible.
- Show informative loading errors for missing or unexpected files; never silently substitute a different sample.
- Display record counts by group, dataset composition, number of missing values, and a data dictionary. Allow viewing and downloading the selected analysis table.
- On startup, use the NBER published sample counts as **validation expectations**, not hard-coded replacements for computed counts: original NSW 297 treated + 425 controls; D&W 185 + 260; CPS 15,992; CPS2 2,369; CPS3 429; PSID 2,490; PSID2 253; PSID3 128.

## Interface
**Sidebar:** navigation; dataset selector (all eight choices); persistent explanation of experimental versus observational controls. Do not expose unsupported analysis choices as if they are valid.

**Page 1, Data Explorer:**
- Summary cards: dataset, treated N, control N, total N, and data source type.
- Covariate selector; group selector (treated, control, both); plot-type selector.
- Continuous variables: interactive overlaid/side-by-side histogram, density or ECDF, and box/violin plots; allow bin-count and optional log-like display settings for skewed earnings while preserving zeros.
- Binary variables: grouped proportion bar charts, counts, and proportions (not inappropriate smooth density charts).
- Descriptive summary table by group: N, missing, mean, SD, median, quartiles, min/max where applicable. Show a compact variable-description panel.
- Plotly hover, zoom, legend toggling, and downloadable CSV/figure options where practical.

**Page 2, Group Comparison and Balance:**
- Side-by-side covariate summaries and standardized mean differences (SMD), plus a Love-style dot plot. Define and document the denominator convention, using pooled pre-analysis group SD; do not present an SMD as a causal effect.
- Filters or selection for variables to display; tooltips with each group's mean/proportion and SMD.
- Highlight sample comparability visually, but explain that observed balance neither proves nor disproves random assignment and cannot rule out unobserved confounding.

**Page 3, Experimental Benchmark:**
- Available only for Original NSW and D&W NSW experimental selections.
- Display `re78` treated/control means; raw difference in means (treated minus randomized control), standard error, 95% confidence interval (default Welch-style) and optionally a simple two-sided test.
- Show a clear chart with means and uncertainty, plus an estimate/CI plot centered against zero.
- Explain that randomization justifies causal interpretation for the experimental population under standard design assumptions. Label the result **experimental difference-in-means estimate**, not an observed individual causal effect or an independently observed finite-sample ATE/ATT.
- On observational selections, show a link/message pointing to the future observational-comparison page; **do not label the raw NSW+CPS/PSID difference as an experimental benchmark**.

All pages should include a concise, collapsible **Concept / Assumptions / Interpretation** section. Keep graphs and numerical outputs simultaneously visible where possible.

## Architecture and suggested modules
- `app.py`: Streamlit entry and navigation, state initialization.
- `pages/`: dataset explorer, balance comparison, experimental benchmark; placeholders for future phases.
- `data/registry.py`, `data/loader.py`, `data/validation.py`: choice definitions, source mapping, normalized schema, group construction.
- `analysis/descriptives.py`, `analysis/balance.py`, `analysis/experimental.py`: pure tested statistical functions.
- `visualization/distributions.py`, `visualization/balance.py`, `visualization/effects.py`: Plotly figures without embedded estimation logic.
- `tests/`: loader, dataset-combination, statistics, and edge-case tests.
- `README.md`, `requirements.txt`, optional `config.toml`: install/run instructions and local file-path configuration.

Use Streamlit, pandas, NumPy, Plotly, SciPy, statsmodels (if useful), and pytest. Avoid adding more frameworks in this phase.

## Acceptance criteria
1. Launch with `streamlit run app.py`; all eight dataset choices work using the local files.
2. Every choice displays the *actual* treated/control composition and source without conflating experimental and observational controls.
3. All valid covariates can be explored with appropriate interactive distributions, group summaries, and balance plots.
4. The `re74` availability restriction is enforced and explained for Original NSW comparisons.
5. Both experimental datasets yield reproducible difference-in-means estimates and confidence intervals; observational configurations are not mislabeled experimental.
6. Missing files, missing variables, zero-variance variables, and tiny or empty filtered groups fail gracefully with useful messages.
7. Statistical calculations are independent of UI and covered by unit tests. Later pages remain scaffolded but inactive.

## Reference
Dataset inventory and original variable descriptions: https://users.nber.org/~rdehejia/nswdata.html
