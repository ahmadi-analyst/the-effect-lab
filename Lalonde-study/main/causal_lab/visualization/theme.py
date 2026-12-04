"""Shared chart styling.

Group colors follow the group's identity (treated vs comparison), never its
rank, and are the first two slots of a CVD-validated categorical palette, with
separate steps for light and dark surfaces.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go


@dataclass(frozen=True)
class Palette:
    treated: str
    control: str
    single: str
    text: str
    muted: str
    grid: str
    reference: str
    band: str
    surface: str
    adjusted: str  # third categorical slot: regression-adjusted / model-based estimates

    def group(self, treat: int) -> str:
        return self.treated if treat == 1 else self.control


LIGHT = Palette(
    treated="#2a78d6", control="#eb6834", single="#2a78d6", text="#0b0b0b", muted="#52514e",
    grid="rgba(11,11,11,0.08)", reference="#8a8984", band="rgba(138,137,132,0.12)", surface="#ffffff", adjusted="#1baf7a",
)
DARK = Palette(
    treated="#3987e5", control="#d95926", single="#3987e5", text="#f0efec", muted="#c3c2b7",
    grid="rgba(240,239,236,0.10)", reference="#8a8984", band="rgba(195,194,183,0.12)", surface="#0e1117", adjusted="#199e70",
)


def palette(dark: bool = False) -> Palette:
    return DARK if dark else LIGHT


# Categorical slots in fixed order (CVD-validated reference palette). The data
# panel allows at most three groups (MAX_GROUPS), and the first three slots pass
# every pairwise check. Comparison groups also carry a dashed line as secondary
# encoding. Extra slots are kept for future pages that may show more series.
CATEGORICAL_LIGHT = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
CATEGORICAL_DARK = ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c")


@dataclass(frozen=True)
class SeriesStyle:
    id: str
    label: str
    color: str
    dashed: bool = False  # comparison (control) groups

    @property
    def dash(self) -> str:
        return "dash" if self.dashed else "solid"


def series_styles(specs, dark: bool = False) -> list[SeriesStyle]:
    """Colors by position in the canonical series order (see ``Selection.series``)."""
    colors = CATEGORICAL_DARK if dark else CATEGORICAL_LIGHT
    if len(specs) > len(colors):
        raise ValueError(f"At most {len(colors)} series can be styled.")
    return [SeriesStyle(s.id, s.label, colors[i], dashed=not s.is_treated) for i, s in enumerate(specs)]


def base_layout(fig: go.Figure, pal: Palette, *, title: str | None = None, height: int = 420) -> go.Figure:
    fig.update_layout(
        title=dict(text=title) if title else None,
        height=height,
        margin=dict(l=8, r=8, t=48 if title else 16, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title=None),
        hoverlabel=dict(namelength=-1),
        barcornerradius=4,
        bargap=0.12,
        bargroupgap=0.06,
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=pal.grid, ticks="")
    fig.update_yaxes(gridcolor=pal.grid, zeroline=False, ticks="")
    return fig


def fmt_dollars(x: float) -> str:
    return f"${x:,.0f}"


# Log-like scale for skewed, non-negative earnings: log10(1 + x) keeps zeros at 0.
EARNINGS_TICKS = np.array([0, 10, 100, 1_000, 10_000, 100_000])


def _compact_dollars(x: float) -> str:
    return f"${x / 1000:,.0f}k" if x >= 1000 else f"${x:,.0f}"


def log1p_axis(max_value: float) -> dict:
    ticks = EARNINGS_TICKS[EARNINGS_TICKS <= max(max_value, 1) * 1.05]
    return dict(tickvals=np.log10(1 + ticks), ticktext=[_compact_dollars(t) for t in ticks], tickangle=0)


def to_log1p(values: np.ndarray) -> np.ndarray:
    return np.log10(1 + np.clip(values, 0, None))


PLOTLY_CONFIG = {
    "displaylogo": False,
    "toImageButtonOptions": {"format": "png", "scale": 2},
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}
