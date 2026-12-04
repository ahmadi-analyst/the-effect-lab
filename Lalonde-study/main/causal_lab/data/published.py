"""Published unadjusted and regression-adjusted estimates, used only to check this app's numbers against the papers.

Values were transcribed from the PDFs in ``Lalonde-study/papers``. They are never used in any
calculation and the input data are never changed to match them.

* LaLonde (1986), Table 5, column 4: NSW male treated minus comparison-group mean 1978 earnings,
  unadjusted, in 1982 dollars, standard errors in parentheses. Benchmark row "Controls" = the randomized
  NSW control group.
* Dehejia & Wahba (2002), Tables 2 and 3, "Treatment effect (diff. in means)": the RE74 subsample (D&W),
  1982 US dollars. Those tables report only the full CPS and full PSID comparison groups; the PDF prints
  the observational estimates without their minus sign (the text confirms "-$8,498").

The Dehejia & Wahba (1999) PDF in the folder is a scanned image, so nothing is transcribed from it.
"""

from __future__ import annotations

from dataclasses import dataclass

BENCHMARK = "benchmark"  # comparison key for the experimental row


@dataclass(frozen=True)
class PublishedEstimate:
    experimental: str  # source key of the experimental sample: "nsw" or "nsw_dw"
    comparison: str    # BENCHMARK or an observational source key
    estimate: float
    se: float
    citation: str
    note: str = ""


_L = "LaLonde (1986), Table 5, col. 4"
_DW = "Dehejia & Wahba (2002), Tables 2–3"
_SUBSET = ("The NBER file is very similar to, but not the same as, LaLonde's subset "
           "(2,369 vs 1,283 rows for CPS-SSA-2; 429 vs 305 for CPS-SSA-3), so the estimate differs.")

PUBLISHED: tuple[PublishedEstimate, ...] = (
    PublishedEstimate("nsw", BENCHMARK, 886, 476, _L),
    PublishedEstimate("nsw", "psid", -15_578, 913, _L, "LaLonde reports 2,493 rows; the NBER file has 2,490."),
    PublishedEstimate("nsw", "psid2", -4_020, 781, _L),
    PublishedEstimate("nsw", "psid3", 697, 760, _L),
    PublishedEstimate("nsw", "cps", -8_870, 562, _L),
    PublishedEstimate("nsw", "cps2", -4_095, 537, _L, _SUBSET),
    PublishedEstimate("nsw", "cps3", -1_300, 590, _L, _SUBSET),
    PublishedEstimate("nsw_dw", BENCHMARK, 1_794, 633, _DW),
    PublishedEstimate("nsw_dw", "cps", -8_498, 583, _DW),
    PublishedEstimate("nsw_dw", "psid", -15_205, 657, _DW),
)


def published_for(experimental: str) -> dict[str, PublishedEstimate]:
    """Published estimates for one experimental sample, keyed by comparison (BENCHMARK or source key)."""
    return {p.comparison: p for p in PUBLISHED if p.experimental == experimental}


# ------------------------------------------------------------------------------------------- regression-adjusted
# Phase 3 check. Each row names the model preset (``analysis.regression.PRESETS``) that reproduces the paper's
# specification. The BENCHMARK row is the same regression fitted on the experimental sample (treated +
# randomized control); every other row uses NSW treated + that observational file only.
#
# * LaLonde (1986), Table 5, col. 5 "Post-training year 1978, adjusted": age, age squared, years of schooling,
#   high-school dropout status and race (black, Hispanic); classical OLS standard errors.
# * Dehejia & Wahba (2002), Tables 2-3, "Regression treatment effect": all covariates linearly, which with these
#   files means age, schooling, black, Hispanic, married, no degree, RE74, RE75 and the U74/U75 zero-earnings
#   indicators; bootstrap standard errors (500 replications), which happen to match the classical OLS SEs closely.

@dataclass(frozen=True)
class PublishedRegression:
    experimental: str
    comparison: str  # BENCHMARK or an observational source key
    preset: str      # key of the model preset that reproduces the published specification
    estimate: float
    se: float
    citation: str
    note: str = ""


_L5 = "LaLonde (1986), Table 5, col. 5"
_DWR = "Dehejia & Wahba (2002), Tables 2–3"

PUBLISHED_REGRESSION: tuple[PublishedRegression, ...] = (
    PublishedRegression("nsw", BENCHMARK, "lalonde", 798, 472, _L5),
    PublishedRegression("nsw", "psid", "lalonde", -8_067, 990, _L5),
    PublishedRegression("nsw", "psid2", "lalonde", -3_482, 935, _L5),
    PublishedRegression("nsw", "psid3", "lalonde", -509, 967, _L5),
    PublishedRegression("nsw", "cps", "lalonde", -4_416, 557, _L5),
    PublishedRegression("nsw", "cps2", "lalonde", -1_675, 672, _L5, _SUBSET),
    PublishedRegression("nsw", "cps3", "lalonde", 224, 766, _L5, _SUBSET),
    PublishedRegression("nsw_dw", BENCHMARK, "dw", 1_672, 638, _DWR, "The paper reports bootstrap SEs (500 replications)."),
    PublishedRegression("nsw_dw", "cps", "dw", 1_066, 554, _DWR, "The paper reports bootstrap SEs (500 replications)."),
    PublishedRegression("nsw_dw", "psid", "dw", 4, 1_014, _DWR, "The paper reports bootstrap SEs (500 replications)."),
)


def published_regression_for(experimental: str) -> list[PublishedRegression]:
    return [p for p in PUBLISHED_REGRESSION if p.experimental == experimental]
