"""Figures for the Regression lab: estimate comparison and residual diagnostics.

Everything is drawn from precomputed results (``analysis.regression`` / ``analysis.experimental``);
no estimation happens here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import plotly.graph_objects as go

from causal_lab.analysis import descriptives as desc
from causal_lab.visualization.theme import Palette, SeriesStyle, base_layout

Kind = Literal["experimental", "unadjusted", "adjusted"]


def _usd(x: float) -> str:
    return f"−${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


@dataclass(frozen=True)
class EstimateRow:
    """One row of the dot-and-whisker chart."""

    label: str      # y-axis label
    kind: Kind
    estimand: str   # e.g. "experimental difference-in-means estimate"
    estimate: float
    ci_low: float
    ci_high: float
    se: float
    detail: str = ""  # extra hover lines (HTML), e.g. sample sizes and SE type


# Legend name, palette attribute and marker per kind. Color follows the kind of estimate, never the row's rank.
_KINDS: dict[Kind, tuple[str, str, str]] = {
    "experimental": ("Experimental benchmark", "single", "diamond"),
    "unadjusted": ("Unadjusted observational", "control", "circle"),
    "adjusted": ("Regression-based (observational)", "adjusted", "square"),
}


def estimates_figure(rows: Sequence[EstimateRow], pal: Palette, *, x_title: str, level: str = "95%") -> go.Figure:
    """Horizontal estimates with CIs, rows top to bottom in the given order, dotted line at $0."""
    names = [r.label for r in rows]
    fig = go.Figure()
    fig.add_shape(type="line", x0=0, x1=0, y0=-0.45, y1=len(rows) - 0.55, yref="y", layer="below",
                  line=dict(color=pal.reference, width=1, dash="dot"))
    for kind, (legend, attr, symbol) in _KINDS.items():
        sel = [r for r in rows if r.kind == kind]
        if not sel:
            continue
        color = getattr(pal, attr)
        fig.add_trace(go.Scatter(
            x=[r.estimate for r in sel], y=[r.label for r in sel], mode="markers", name=legend,
            marker=dict(size=13, color=color, symbol=symbol, line=dict(color=pal.surface, width=2)),
            error_x=dict(type="data", symmetric=False, array=[r.ci_high - r.estimate for r in sel],
                         arrayminus=[r.estimate - r.ci_low for r in sel], color=color, thickness=2, width=8),
            hovertemplate=[f"<b>{r.label}</b><br><i>{r.estimand}</i><br>Estimate: {_usd(r.estimate)} "
                           f"(SE {_usd(r.se)})<br>{level} CI: {_usd(r.ci_low)} to {_usd(r.ci_high)}"
                           f"{'<br>' + r.detail if r.detail else ''}<extra></extra>" for r in sel],
        ))
    lows = [r.ci_low for r in rows] + [0.0]
    highs = [r.ci_high for r in rows] + [0.0]
    pad = 0.08 * (max(highs) - min(lows) or 1)
    base_layout(fig, pal, height=130 + 56 * len(rows))
    fig.update_layout(margin=dict(l=8, r=16, t=40, b=8), legend=dict(y=1.04))
    fig.update_xaxes(range=[min(lows) - pad, max(highs) + pad], tickformat="$,.0f", showgrid=True,
                     gridcolor=pal.grid, title_text=x_title)
    fig.update_yaxes(categoryorder="array", categoryarray=names[::-1], showgrid=False, zeroline=False,
                     range=[-0.7, len(rows) - 0.3])
    return fig


def residual_histogram(groups: Sequence[tuple[SeriesStyle, np.ndarray]], pal: Palette, *, bins: int = 50) -> go.Figure:
    """Residual distribution per group, as percent of the group, on shared bins."""
    edges = desc.shared_bin_edges([r for _, r in groups], bins)
    centers, width = (edges[:-1] + edges[1:]) / 2, np.diff(edges)
    fig = go.Figure()
    for style, resid in groups:
        counts, _ = np.histogram(resid, bins=edges)
        pct = 100 * counts / max(len(resid), 1)
        fig.add_trace(go.Bar(
            x=centers, y=pct, width=width, name=style.label, marker=dict(color=style.color, line=dict(width=0)),
            opacity=0.55 if len(groups) > 1 else 0.85,
            customdata=np.c_[edges[:-1], edges[1:], counts],
            hovertemplate=(f"<b>{style.label}</b><br>Residual %{{customdata[0]:$,.0f}} to %{{customdata[1]:$,.0f}}"
                           "<br>%{y:.1f}% of group (n = %{customdata[2]:,})<extra></extra>"),
        ))
    base_layout(fig, pal, height=300)
    fig.update_layout(barmode="overlay", bargap=0)
    fig.update_xaxes(title_text="Residual (observed − fitted 1978 earnings, USD)", tickformat="$,.0f")
    fig.update_yaxes(title_text="Percent of group", ticksuffix="%")
    return fig


def residual_vs_fitted(groups: Sequence[tuple[SeriesStyle, np.ndarray, np.ndarray]], pal: Palette) -> go.Figure:
    """Residuals against fitted values; a funnel or curve suggests heteroskedasticity or a missing term."""
    fig = go.Figure()
    fig.add_hline(y=0, line=dict(color=pal.reference, width=1, dash="dot"))
    # Largest group first, so the smaller (usually treated) group is drawn on top.
    for style, fitted, resid in sorted(groups, key=lambda g: -len(g[1])):
        fig.add_trace(go.Scattergl(
            x=fitted, y=resid, mode="markers", name=style.label,
            marker=dict(color=style.color, size=5, opacity=0.45 if len(fitted) > 1000 else 0.7),
            hovertemplate=(f"<b>{style.label}</b><br>Fitted %{{x:$,.0f}}<br>Residual %{{y:$,.0f}}<extra></extra>"),
        ))
    base_layout(fig, pal, height=300)
    fig.update_xaxes(title_text="Fitted 1978 earnings (USD)", tickformat="$,.0f", showgrid=True, gridcolor=pal.grid)
    fig.update_yaxes(title_text="Residual (USD)", tickformat="$,.0f")
    return fig
