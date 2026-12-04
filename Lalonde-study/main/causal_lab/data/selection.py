"""The user's dataset selection, turned into an ordered list of series.

Series order is canonical (registry order, treated before control) rather than
click order, so a given selection is always drawn and tabulated the same way.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from causal_lab.data.registry import MAX_GROUPS, SOURCES, SeriesSpec


class SelectionError(ValueError):
    pass


@dataclass(frozen=True)
class Selection:
    sources: tuple[str, ...]
    # Treat values chosen per experimental source; observational sources always use (0,).
    groups: Mapping[str, tuple[int, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        unknown = [s for s in self.sources if s not in SOURCES]
        if unknown:
            raise SelectionError(f"Unknown dataset(s): {', '.join(unknown)}")
        if len(set(self.sources)) != len(self.sources):
            raise SelectionError("A dataset was selected twice.")
        n_series = sum(len(self.groups_for(s)) for s in self.sources)
        if n_series > MAX_GROUPS:
            raise SelectionError(f"At most {MAX_GROUPS} groups can be compared (treated + control counts as 2); "
                                 f"this selection has {n_series}.")

    @property
    def ordered_sources(self) -> tuple[str, ...]:
        chosen = set(self.sources)
        return tuple(k for k in SOURCES if k in chosen)

    def groups_for(self, source: str) -> tuple[int, ...]:
        available = SOURCES[source].groups
        picked = tuple(g for g in self.groups.get(source, available) if g in available)
        return tuple(sorted(picked or available, reverse=True))

    def series(self) -> list[SeriesSpec]:
        return [SeriesSpec(src, g) for src in self.ordered_sources for g in self.groups_for(src)]


def make_selection(sources: Iterable[str], groups: Mapping[str, Iterable[int]] | None = None) -> Selection:
    groups = groups or {}
    return Selection(tuple(sources), {k: tuple(v) for k, v in groups.items()})


@dataclass(frozen=True)
class ObservationalDesign:
    """Phase 2 design: one experimental sample's treated group, compared with its own randomized control
    (the benchmark) and, separately, with each chosen observational control file.

    Unlike ``Selection`` there is no ``MAX_GROUPS`` cap: estimates are tabulated, not overlaid. Each
    observational file stays its own comparison group; files are never pooled with each other or with the
    randomized control.
    """

    experimental: str
    observational: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.experimental not in SOURCES or not SOURCES[self.experimental].is_experimental:
            raise SelectionError(f"{self.experimental!r} is not an experimental sample "
                                 f"(choose one of: {', '.join(k for k, s in SOURCES.items() if s.is_experimental)}).")
        bad = [k for k in self.observational if k not in SOURCES or SOURCES[k].is_experimental]
        if bad:
            raise SelectionError(f"Not an observational comparison file: {', '.join(map(repr, bad))}.")
        if len(set(self.observational)) != len(self.observational):
            raise SelectionError("An observational comparison group was selected twice.")

    @property
    def treated(self) -> SeriesSpec:
        return SeriesSpec(self.experimental, 1)

    @property
    def benchmark_control(self) -> SeriesSpec:
        return SeriesSpec(self.experimental, 0)

    @property
    def comparisons(self) -> list[SeriesSpec]:
        """Observational control groups in registry order (click order does not matter)."""
        chosen = set(self.observational)
        return [SeriesSpec(k, 0) for k in SOURCES if k in chosen]

    @property
    def sources(self) -> tuple[str, ...]:
        return (self.experimental, *(s.source for s in self.comparisons))

    def series(self) -> list[SeriesSpec]:
        return [self.treated, self.benchmark_control, *self.comparisons]


def make_observational_design(experimental: str, observational: Iterable[str] = ()) -> ObservationalDesign:
    return ObservationalDesign(experimental, tuple(observational))
