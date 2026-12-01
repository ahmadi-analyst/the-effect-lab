"""Explicit registry of the raw source files and the groups they contain.

The unit the user selects is a *source file*. Inside
an experimental file the user also picks the treated and/or randomized-control
group. Each (file, group) pair becomes one *series* (at most ``MAX_GROUPS``) - the thing that is
plotted, summarized and compared. Series always keep their origin, so original
NSW, the Dehejia-Wahba subsample and observational comparison groups can never
be silently swapped or pooled.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Design(str, Enum):
    EXPERIMENTAL = "experimental"
    OBSERVATIONAL = "observational"


class Role(str, Enum):
    EXPERIMENTAL_TREATED = "experimental treated"
    EXPERIMENTAL_CONTROL = "experimental control"
    OBSERVATIONAL_CONTROL = "observational control"


# At most three groups (series) are compared at once. An experimental file with
# both treated and control selected uses two of the three slots.
MAX_GROUPS = 3


@dataclass(frozen=True)
class SourceFile:
    key: str
    filename: str
    short: str           # compact label used in legends, e.g. "CPS-SSA-1"
    name: str            # full name shown in summary bars
    design: Design
    control_source: str  # what kind of comparison group the file provides
    description: str
    # NBER published counts, used only as validation expectations: {treat value: n}.
    expected_counts: dict[int, int]
    has_re74: bool = True

    @property
    def is_experimental(self) -> bool:
        return self.design is Design.EXPERIMENTAL

    @property
    def groups(self) -> tuple[int, ...]:
        """Treat values present in this file (1 = treated, 0 = control), treated first."""
        return tuple(sorted(self.expected_counts, reverse=True))


_CPS = "Current Population Survey – Social Security Administration File"
_PSID = "Panel Study of Income Dynamics"

SOURCES: dict[str, SourceFile] = {
    s.key: s
    for s in [
        SourceFile(
            "nsw", "nsw.dta", "NSW", "NSW experiment (LaLonde 1986)", Design.EXPERIMENTAL,
            "Experimental · randomized control",
            "National Supported Work experiment, male participants, as analyzed by LaLonde (1986). "
            "Randomized treated and control groups. 1974 earnings are not available.",
            {1: 297, 0: 425}, has_re74=False,
        ),
        SourceFile(
            "nsw_dw", "nsw_dw.dta", "D&W", "NSW subsample (Dehejia & Wahba)", Design.EXPERIMENTAL,
            "Experimental · randomized control",
            "Subset of the NSW experiment used by Dehejia & Wahba (1999, 2002): participants for whom 1974 "
            "earnings can be obtained. Still randomized, but a different sample from the original NSW.",
            {1: 185, 0: 260},
        ),
        SourceFile(
            "cps", "cps_controls.dta", "CPS-SSA-1", f"{_CPS} (CPS-SSA-1)", Design.OBSERVATIONAL,
            "Observational · CPS-SSA survey",
            "Full CPS-SSA comparison sample used by LaLonde (1986).", {0: 15992},
        ),
        SourceFile(
            "cps2", "cps_controls2.dta", "CPS-SSA-2", f"{_CPS} (CPS-SSA-2)", Design.OBSERVATIONAL,
            "Observational · CPS-SSA survey",
            "LaLonde's CPS subset of men not working when surveyed in March 1976.", {0: 2369},
        ),
        SourceFile(
            "cps3", "cps_controls3.dta", "CPS-SSA-3", f"{_CPS} (CPS-SSA-3)", Design.OBSERVATIONAL,
            "Observational · CPS-SSA survey",
            "LaLonde's CPS subset of men not working in March 1976 with 1975 income below the poverty level.",
            {0: 429},
        ),
        SourceFile(
            "psid", "psid_controls.dta", "PSID-1", f"{_PSID} (PSID-1)", Design.OBSERVATIONAL,
            "Observational · PSID survey",
            "Full PSID comparison sample used by LaLonde (1986).", {0: 2490},
        ),
        SourceFile(
            "psid2", "psid_controls2.dta", "PSID-2", f"{_PSID} (PSID-2)", Design.OBSERVATIONAL,
            "Observational · PSID survey",
            "LaLonde's PSID subset of men not working when surveyed in 1976.", {0: 253},
        ),
        SourceFile(
            "psid3", "psid_controls3.dta", "PSID-3", f"{_PSID} (PSID-3)", Design.OBSERVATIONAL,
            "Observational · PSID survey",
            "LaLonde's PSID subset of men not working in 1975 or 1976.", {0: 128},
        ),
    ]
}

EXPERIMENTAL_SOURCES = tuple(k for k, s in SOURCES.items() if s.is_experimental)
OBSERVATIONAL_SOURCES = tuple(k for k, s in SOURCES.items() if not s.is_experimental)


def get_source(key: str) -> SourceFile:
    try:
        return SOURCES[key]
    except KeyError as exc:
        raise KeyError(f"Unknown source {key!r}. Valid: {', '.join(SOURCES)}") from exc


@dataclass(frozen=True)
class SeriesSpec:
    """One group from one file: the unit that is plotted and compared."""

    source: str
    treat: int

    @property
    def id(self) -> str:
        return f"{self.source}:{self.treat}"

    @property
    def file(self) -> SourceFile:
        return SOURCES[self.source]

    @property
    def role(self) -> Role:
        if not self.file.is_experimental:
            return Role.OBSERVATIONAL_CONTROL
        return Role.EXPERIMENTAL_TREATED if self.treat == 1 else Role.EXPERIMENTAL_CONTROL

    @property
    def label(self) -> str:
        if not self.file.is_experimental:
            return self.file.short
        return f"{self.file.short} {'treated' if self.treat == 1 else 'control'}"

    @property
    def is_treated(self) -> bool:
        return self.treat == 1
