# Phase 3: Regression Lab

Status: **implemented** (`main/app_pages/regression.py`). This document describes the code as built.

## Objective
Explore two different uses of regression for estimating the NSW training effect from observational controls,
always next to the experimental benchmark of the selected NSW sample:

| Tab | Question | Origin |
|---|---|---|
| **A. Pooled OLS** | Does adjusting for characteristics bring the treated-vs-survey difference close to the benchmark? | LaLonde (1986) Table 5 regression adjustment |
| **B. Regression-based ATT** | Can a model fitted on survey controls predict what the treated would have earned without training? | Educational extension (outcome-regression / imputation ATT) |

## Interface
- **Sidebar:** navigation only (section "Phase 3 · Regression").
- **Left sample panel** (same convention as the Observational comparison page): one experimental sample (NSW or
  D&W) and **one** observational file (CPS-SSA-1/2/3, PSID-1/2/3). First-visit defaults come from the Phase 2
  page, then the Phase 1 selection, else NSW + CPS-SSA-1.
- **Badges:** treated (blue), observational controls (orange), randomized control marked *benchmark only* (green).
- **Two tabs**, rendered lazily; each runs as a fragment and keeps its own widget state (keys `reg_a_*`, `reg_b_*`;
  covariate choices are stored per experimental sample).
- **Each tab starts with "Understanding this method":** main question, training data (names the selected
  samples and their n), main result, and a collapsible *Mathematical explanation*.
- **Model specification** (both tabs): covariate pills limited to variables recorded in both groups; model form
  *Linear additive* / *Squared terms* / *Treatment interactions* (tab A only); buttons for the published
  specifications; a LaTeX formula preview. Squared or interaction terms whose base covariate is not selected
  are listed as left out, never silently used.
- A shared **Concept · Assumptions · Interpretation** section closes the page.

## Data and samples
- Fitting sample = NSW treated (T = 1) + the chosen observational file (T = 0). The randomized NSW control is
  never in a regression; T is defined by group membership.
- Covariates: `age, educ, black, hisp, married, nodegree, re74, re75` plus derived `u74`, `u75` = 1{earnings = 0},
  which Dehejia & Wahba (2002) use. `re78` is the outcome only.
- **Missing variables:** a covariate not recorded for a whole group (original NSW: `re74`, hence `u74`) is not
  offered, and the analysis functions refuse it. **Missing values:** listwise deletion on the model variables,
  reported per group and per variable; observed and predicted treated means always use the same treated rows.
- Outcome and units are identical across files: 1978 earnings, 1982 US dollars.

## Statistics (`causal_lab/analysis/regression.py`)
**Tab A, `pooled_ols`:** statsmodels OLS of `re78` on `[1, T, X, squares, T·X]`.
- $Y_i=\beta_0+\tau T_i+\boldsymbol\beta^{\top}X_i+\epsilon_i$; reported: coefficient, SE, t, p, 95% CI for every
  term, N per group, exclusions, R², adjusted R², residual SE.
- SEs: **HC3** by default (HC1 and classical selectable); t-based CIs and p-values with n − k df.
- With treatment interactions, $\hat\tau$ is the effect at X = 0 and is labelled so. The page also reports the
  **average effect standardized over the treated**, $\hat\tau+\hat\gamma^{\top}\bar X_T$, with SE
  $\sqrt{g^{\top}\hat V g}$ from the same (robust) covariance.

**Tab B, `regression_att`:** OLS of `re78` on `[1, X, squares]` among the observational controls only (no
treatment term, interactions refused).
- $\widehat m_0(X_i)=\widehat E[Y\mid T=0,X_i]$; $\widehat{ATT}_{reg}=N_T^{-1}\sum_{T_i=1}[Y_i-\widehat m_0(X_i)]$.
- Reported: observed treated mean, mean predicted untreated earnings, ATT, 95% percentile-bootstrap CI and
  bootstrap SE, N treated / N controls, share of negative predictions.
- **Bootstrap:** default 500 replications (200–2,000 selectable), seed configurable (default 12345). Treated and
  controls are resampled separately at their original sizes and $\widehat m_0$ is refitted each time (NumPy
  least squares). Rank-deficient resamples are skipped and counted. About 1 s for CPS-SSA-1 at 500 replications;
  results are cached.
- Identity used as a test: tab A with every covariate interacted with T, averaged over the treated, equals tab B.

**Shared:** the benchmark and the unadjusted difference come from `analysis.observational.unadjusted_comparisons`,
which calls the Phase 1 `difference_in_means` (Welch SE, t-based 95% CI) on the selected sample's own groups.

**Diagnostics:** residual histogram and residual-vs-fitted plot (tab A by group; tab B controls only); covariate
ranges (means, min/max, share of treated outside the control range and outside the controls' 1st–99th
percentiles); a multivariate extrapolation check (share of treated whose Mahalanobis distance from the control
mean exceeds the controls' 99th percentile), with a warning above 5%.

## Visualizations (`causal_lab/visualization/regression.py`)
- `estimates_figure`: horizontal dot-and-whisker, 95% CIs, dotted line at $0, hover with estimand, SE, CI and Ns.
  Blue diamond = experimental benchmark; orange circle = unadjusted observational difference; green square =
  regression-based estimate (third slot of the validated categorical palette).
  - Tab A rows: benchmark, unadjusted, adjusted coefficient (with interactions: average effect over treated
    *and* the coefficient at X = 0).
  - Tab B rows: benchmark, unadjusted (toggle), regression-based ATT.
- Tab B observed-vs-predicted distribution of the same treated people (histogram, density or ECDF); observed is a
  solid line labelled *data*, predictions dashed and labelled *model*.
- `residual_histogram`, `residual_vs_fitted` (WebGL scatter for the 16k CPS rows).

## Published results (in-app check and tests)
Classical OLS SEs, NBER files:

| Sample | Comparison | Published (SE) | This app (classical SE / HC3 SE) |
|---|---|---|---|
| NSW, LaLonde Table 5 col. 5 (age, age², educ, nodegree, black, hisp) | randomized control | 798 (472) | 798 (472 / 491) |
| | PSID-1 / PSID-2 / PSID-3 | −8,067 (990) / −3,482 (935) / −509 (967) | identical estimates and SEs |
| | CPS-SSA-1 | −4,416 (557) | −4,416 (577 / 465) |
| | CPS-SSA-2 / CPS-SSA-3 | −1,675 (672) / 224 (766) | **−2,341** (620) / **−1** (681): NBER subsets differ from LaLonde's |
| D&W, Tables 2–3 "regression treatment effect" (all covariates + u74, u75) | randomized control | 1,672 (638) | 1,671 (641 / 694) |
| | CPS-SSA-1 / PSID-1 | 1,066 (554) / 4 (1,014) | identical estimates and SEs |

Without `u74`/`u75`, D&W's specification gives 699 (CPS) and 752 (PSID), so those indicators are part of "all
covariates".

## Assumptions and interpretation shown to users
- Pooled $\hat\tau$, regression ATT, unadjusted difference and experimental difference in means are labelled as
  different quantities; only the interacted-and-averaged model and tab B target the effect on the treated.
- Regression does not remove unobserved confounding; R², residuals and fit to the controls do not establish
  causal validity; limited overlap makes estimates depend on extrapolation; estimates are model dependent.

## Out of scope (Phase 3)
Saving experiments or models, model histories, coefficient plots, automated specification curves, propensity
scores, matching, IPW, AIPW, LASSO.

## Tests (`main/tests/test_regression.py`)
Group selection and exclusion of the randomized control; pooled OLS vs statsmodels and a hand-computed HC3 SE/CI;
no-covariate model = difference in means; interaction coefficient vs standardized average; fully interacted
model = regression ATT; control-only fit unaffected by treated outcomes; predictions and ATT by hand; bootstrap
reproducibility, percentile CI and separate resampling sizes; missing values and missing variables; constant
terms; overlap diagnostics; published reproduction; headless page tests (both tabs, D&W preset, interactions,
NSW without `re74`). Phase 1 and 2 tests still pass.
