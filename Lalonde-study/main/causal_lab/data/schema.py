"""Canonical variable schema shared by every dataset.

Raw Stata files use ``education`` and ``hispanic``; they are renamed to the
canonical ``educ`` and ``hisp``. ``re78`` is the post-treatment outcome and is
deliberately *not* listed as a baseline covariate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Kind = Literal["continuous", "binary", "outcome"]

RAW_TO_CANONICAL: dict[str, str] = {"education": "educ", "hispanic": "hisp"}


@dataclass(frozen=True)
class Variable:
    name: str
    label: str
    kind: Kind
    description: str
    unit: str = ""

    @property
    def is_earnings(self) -> bool:
        return self.name.startswith("re")


VARIABLES: dict[str, Variable] = {
    v.name: v
    for v in [
        Variable("age", "Age", "continuous", "Age in years at baseline.", "years"),
        Variable("educ", "Education", "continuous", "Years of schooling completed.", "years"),
        Variable("black", "Black", "binary", "1 if the participant is Black."),
        Variable("hisp", "Hispanic", "binary", "1 if the participant is Hispanic."),
        Variable("married", "Married", "binary", "1 if married at baseline."),
        Variable("nodegree", "No degree", "binary", "1 if the participant has no high-school degree."),
        Variable(
            "re74",
            "Earnings 1974",
            "continuous",
            "Real annual earnings in 1974 (pre-treatment), in 1982 US dollars. Absent from the original NSW file; "
            "for the D&W subsample it is constructed from pre-randomization earnings history.",
            "USD",
        ),
        Variable("re75", "Earnings 1975", "continuous", "Real annual earnings in 1975 (pre-treatment), in 1982 US dollars.", "USD"),
        Variable(
            "re78",
            "Earnings 1978 (outcome)",
            "outcome",
            "Real annual earnings in 1978 (1982 US dollars), measured after the program. This is the outcome, "
            "not a baseline covariate.",
            "USD",
        ),
    ]
}

CONTINUOUS_COVARIATES: tuple[str, ...] = ("age", "educ", "re74", "re75")
BINARY_COVARIATES: tuple[str, ...] = ("black", "hisp", "married", "nodegree")
BASELINE_COVARIATES: tuple[str, ...] = ("age", "educ", "black", "hisp", "married", "nodegree", "re74", "re75")
OUTCOME = "re78"
ALL_ANALYSIS_VARIABLES: tuple[str, ...] = (*BASELINE_COVARIATES, OUTCOME)


def variable_kind(name: str) -> Kind:
    return VARIABLES[name].kind


def is_binary(name: str) -> bool:
    return VARIABLES[name].kind == "binary"
