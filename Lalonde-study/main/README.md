# Causal Inference Lab

A local Streamlit app for exploring LaLonde (1986), Dehejia & Wahba (1999/2002), and core causal-inference
methods. See `../design/01_project_roadmap.md` (all phases) and `../design/02_phase_1_design.md` (current phase).

**Status:** Phase 1 is implemented: Data Explorer, Group Comparison & Balance, Experimental Benchmark.
Phases 2–7 appear in the navigation as inactive placeholders.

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
app_pages/                  one file per page; future/ holds the Phase 2-7 placeholders
causal_lab/
  config.py                 data directory resolution
  data/                     registry (source files, series), selection (up to 3 files), loader, schema, validation
  analysis/                 descriptives, balance (SMD), experimental (difference in means), pure functions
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
