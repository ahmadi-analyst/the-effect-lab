# Causal Inference Lab

A local Streamlit app for exploring LaLonde (1986), Dehejia & Wahba (1999/2002), and core causal-inference
methods. See `../design/01_project_roadmap.md` (all phases), `../design/02_phase_1_design.md` (Phase 1) and
`../design/03_phase_3_regression_design.md` (Phase 3).

**Status:** Phase 1 (Data Explorer, Group Comparison & Balance, Experimental Benchmark), Phase 2
(Observational Comparison) and Phase 3 (Regression Lab) are implemented. Phases 4–7 appear in the navigation as
inactive placeholders.

## Run

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in `.python-version`.

```bash
cd Lalonde-study/main
uv sync                       # create .venv with pinned dependencies
uv run streamlit run app.py   # open http://localhost:8501
uv run pytest                 # tests
```

Without uv: `python -m venv .venv`, activate it, then `pip install -r requirements.txt pytest`.

## Data

The raw Stata files are read from `Lalonde-study/data/` and never modified. To use another folder, set
`CAUSAL_LAB_DATA_DIR` or create `causal_lab.toml` next to `app.py`:

```toml
data_dir = "../data"
```

### Choosing what to compare

The sidebar is for navigating between labs only. Each lab's main area has two parts. On the left is a
full-height **Datasets** panel. On the right are the page's controls, tabs and plots, with the summary bars for the
selected datasets at the bottom.

You can compare up to **3 groups**. Observational files (CPS-SSA, PSID) contain one group each. For NSW and D&W,
choose *Treated only*, *Control only* or *Both (2 groups)*. **Both uses two of the three slots**, so NSW Both
leaves room for one more group. If you tick an experimental file when only one slot is left, it starts as
*Treated only*. Each (file, group) pair is one series: overlaid in charts and side by side in tables. The
selection is shared across labs.

| Checkbox | File | Groups | Type |
|---|---|---|---|
| NSW | `nsw.dta` | 297 treated / 425 control | Experimental · randomized control (LaLonde 1986) |
| D&W | `nsw_dw.dta` | 185 treated / 260 control | Experimental · randomized control (Dehejia & Wahba subsample) |
| CPS-SSA-1/2/3 | `cps_controls*.dta` | 15,992 / 2,369 / 429 | Observational · Current Population Survey – Social Security Administration File |
| PSID-1/2/3 | `psid_controls*.dta` | 2,490 / 253 / 128 | Observational · Panel Study of Income Dynamics |

Each selected file gets a summary bar at the bottom of the panel showing its name, n, type of control source, and color key.
Series are never pooled. The original NSW file has no `re74`, so NSW series are left out of `re74` views
(not imputed). The **Balance** lab computes SMDs of every selected group against a chosen reference group
(usually a treated group). The **Experimental Benchmark** has its own selector that offers only NSW and D&W, so
treated is always compared with its own randomized control.

## Layout

```
app.py                      Streamlit entry: navigation-only sidebar, state
app_pages/                  one file per page; future/ holds the Phase 4-7 placeholders
causal_lab/
  config.py                 data directory resolution
  data/                     registry (source files, series), selection (up to 3 groups; Phase 2 design),
                            loader, schema, validation, published (paper values used only for checks)
  analysis/                 descriptives, balance (SMD), experimental (difference in means),
                            observational (unadjusted comparisons vs the benchmark), regression (pooled
                            OLS, regression ATT, overlap diagnostics; statsmodels), pure functions
  visualization/            Plotly figure builders and theme (no estimation)
  ui/components.py          dataset picker, summary bars, concept panels, downloads
tests/                      data, statistics, and headless app tests (streamlit AppTest)
```

**Adding a data file:** add a `SourceFile` to `causal_lab/data/registry.py` and a checkbox to `OBS_ROWS` (or the
experimental row) in `causal_lab/ui/components.py`.

## Conventions

- **SMD** = (mean_ref − mean_cmp) / sqrt((s_ref² + s_cmp²)/2), against the chosen reference group. Continuous variables use sample variances (ddof = 1);
  binary variables use p(1 − p). The denominator is computed on the unadjusted selected sample.
- **Experimental benchmark** = treated − randomized-control difference in mean `re78`, with a Welch SE and
  t-based CI by default (pooled option). It is shown only for the two experimental samples. Checks: NSW ≈ $886,
  D&W ≈ $1,794.
- Series colors come from a colorblind-validated categorical palette (separate light and dark steps), assigned in
  a fixed order (file order, treated first). Comparison groups also use dashed lines, so identity never relies on
  color alone.

## Phase 2: Observational comparison

The page asks what happens to the estimated effect of NSW training when the randomized controls are replaced by
CPS-SSA or PSID survey respondents, **without any adjustment**. It has its own sample panel on the left (like the
Experimental benchmark). Its first-visit defaults come from the Phase 1 selection.

- **Samples:** choose *one* experimental sample (original NSW or D&W) and any number of the six observational
  files. The treated group of that sample is compared (1) with **its own** randomized control, which gives the
  benchmark, and (2) separately with each observational file. Files are never pooled, the randomized control
  never enters an observational estimate, and one NSW sample is never substituted for the other.
- **Estimates** (`analysis/observational.py`) reuse `difference_in_means` from Phase 1, so the benchmark is the
  same calculation as on the Experimental benchmark page (Welch SE by default, pooled optional, t-based CI at
  90/95/99%):
  - experimental benchmark = mean re78(treated) − mean re78(randomized control): *experimental
    difference-in-means estimate*;
  - unadjusted estimate = mean re78(treated) − mean re78(observational group): *unadjusted association*, not a
    causal effect;
  - **benchmark discrepancy** = unadjusted estimate − benchmark = mean re78(randomized control) − mean
    re78(observational group). The treated mean cancels, so the discrepancy has its own SE and CI from two
    independent samples. It is the gap in this sample, not a directly observed population bias.
- **Charts:** dot-and-whisker plot with the benchmark as its own row (blue diamond); overlaid 1978 earnings and
  pre-treatment covariates (histogram, density, ECDF, box; dollars or log10(1 + $), which keeps zeros); SMDs
  against the treated group, or descriptively against the randomized control. Up to 5 comparison groups are
  overlaid at once (one validated color each); the estimates table always includes every selected group.
- **Missing covariates:** the original NSW file has no `re74`. The page then shows a warning instead of a chart,
  and the SMD for `re74` is left blank. Nothing is imputed.
- **Results table:** sortable, benchmark first, with N, means, SDs, difference, SE, CI and discrepancy (with its
  CI); CSV export.

### Units and published results

All earnings are **1982 US dollars** (LaLonde 1986, notes to Tables 3–5; Dehejia & Wahba 2002, Table 1).
`causal_lab/data/published.py` holds the published unadjusted estimates, used only for the in-app check and the
tests:

| Sample | Comparison | Published (SE) | This app: estimate (pooled SE / Welch SE) |
|---|---|---|---|
| NSW | randomized control | 886 (476) | 886 (472 / 488) |
| NSW | PSID-1 / PSID-2 / PSID-3 | −15,578 (913) / −4,020 (781) / 697 (760) | same estimates; pooled SEs 913 / 781 / 760 |
| NSW | CPS-SSA-1 | −8,870 (562) | −8,870 (562 / 409) |
| NSW | CPS-SSA-2 / CPS-SSA-3 | −4,095 (537) / −1,300 (590) | **−4,195** (533) / **−1,008** (539) |
| D&W | randomized control | 1,794 (633) | 1,794 (633 / 671) |
| D&W | CPS-SSA-1 / PSID-1 | −8,498 (583) / −15,205 (657) | same estimates; Welch SEs 583 / 657 |

NSW rows are from LaLonde (1986) Table 5, column 4; D&W rows from Dehejia & Wahba (2002) Tables 2–3. LaLonde's
SEs match the pooled formula; D&W's observational SEs match Welch. **CPS-SSA-2 and CPS-SSA-3 do not reproduce**:
the NBER files have 2,369 and 429 rows against LaLonde's 1,283 and 305, and NBER notes that they are similar to,
not identical with, his subsets. The data are left as they are. The D&W (1999) PDF is a scanned image, so no
numbers were taken from it.

**Top-coding:** CPS-SSA earnings come from Social Security records capped at the taxable maximum (about $25,000 in
1982 dollars). About 26% of CPS-SSA-1 sit exactly at the cap in 1978. This pulls CPS-SSA means down, and the page
notes it under the earnings charts.

**Not in Phase 2:** regression adjustment, difference-in-differences, propensity scores, matching, weighting, doubly
robust methods and LASSO. These come in later phases.

## Phase 3: Regression lab

Two uses of regression, each compared with the selected NSW sample's own experimental benchmark. Pick **one**
experimental sample and **one** observational file in the left panel; the randomized control never enters a
regression. Each tab opens with an *Understanding this method* panel (question, training data, result,
collapsible formulas) and keeps its own model choices.

- **A. Pooled OLS** (LaLonde-style): `re78` on T + covariates, fitted on NSW treated + the observational file.
  Linear, squared-term or treatment-interaction models; HC3 robust SEs by default (HC1, classical optional).
  With interactions the T coefficient is the effect at covariates = 0, so the page also reports the effect
  averaged over the treated, with its SE. Shows benchmark / unadjusted / adjusted estimates in one chart, the
  coefficient table, residual plots, overlap and extrapolation checks, and a published-results check.
- **B. Regression-based ATT**: a model fitted on the observational controls only predicts each treated person's
  untreated earnings; ATT = mean(observed − predicted), with a percentile bootstrap CI (treated and controls
  resampled separately, model refitted each time; 500 replications and seed 12345 by default). Shows observed
  vs predicted earnings for the same treated people and the ATT next to the benchmark.
- **Covariates:** age, education, black, Hispanic, married, no degree, re74, re75, plus `u74`/`u75` (no earnings
  in 1974/1975, derived from re74/re75, as in Dehejia & Wahba). With the original NSW sample `re74`/`u74` are not
  offered (not recorded, not imputed). Missing values would be dropped listwise and reported per group.
- **Presets** reproduce the papers (classical SEs, in-app check and tests):

| Sample | Specification | Comparison | Published | This app |
|---|---|---|---|---|
| NSW | LaLonde Table 5 col. 5: age, age², educ, nodegree, black, hisp | randomized control / PSID-1 / PSID-2 / PSID-3 / CPS-SSA-1 | 798 / −8,067 / −3,482 / −509 / −4,416 | identical |
| NSW | same | CPS-SSA-2 / CPS-SSA-3 | −1,675 / 224 | **−2,341 / −1** (NBER subsets differ) |
| D&W | Tables 2–3: all covariates linearly + u74, u75 | randomized control / CPS-SSA-1 / PSID-1 | 1,672 / 1,066 / 4 | 1,671 / 1,066 / 4 |

**Not in Phase 3:** saving models or experiments, coefficient plots, specification curves, propensity scores,
matching, IPW, AIPW, LASSO.
