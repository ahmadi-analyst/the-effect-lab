"""Dataset registry, selection, loading and validation."""

from causal_lab.data.loader import (
    SERIES_COL,
    DataLoadError,
    SourceData,
    assemble,
    availability,
    load_source,
    read_source,
    series_availability,
)
from causal_lab.data.registry import (
    EXPERIMENTAL_SOURCES,
    MAX_GROUPS,
    OBSERVATIONAL_SOURCES,
    SOURCES,
    Design,
    Role,
    SeriesSpec,
    SourceFile,
    get_source,
)
from causal_lab.data.selection import (
    ObservationalDesign,
    Selection,
    SelectionError,
    make_observational_design,
    make_selection,
)

__all__ = [
    "DataLoadError", "Design", "EXPERIMENTAL_SOURCES", "MAX_GROUPS", "OBSERVATIONAL_SOURCES", "ObservationalDesign",
    "Role", "SERIES_COL", "SOURCES", "Selection", "SelectionError", "SeriesSpec", "SourceData", "SourceFile",
    "assemble", "availability", "get_source", "load_source", "make_observational_design", "make_selection",
    "read_source", "series_availability",
]
