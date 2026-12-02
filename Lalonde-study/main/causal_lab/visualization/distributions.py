"""Distribution figures for one variable, overlaid across selected series.

Each series is drawn in its own identity color (``theme.series_styles``);
comparison groups use dashed lines. Histograms default to percent-of-group
because series sizes range from ~130 (PSID-3) to ~16,000 (CPS-SSA-1).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from causal_lab.analysis import descriptives as desc
from causal_lab.visualization.theme import Palette, SeriesStyle, base_layout, log1p_axis, to_log1p

Scale = Literal["linear", "log1p"]
SERIES_COL = "series"


def _values(df: pd.DataFrame, variable: str, series: Sequence[SeriesStyle]) -> dict[str, np.ndarray]:
    return {s.id: desc.clean_numeric(df.loc[df[SERIES_COL] == s.id, variable]) for s in series}


def _transform(values: np.ndarray, scale: Scale) -> np.ndarray:
    return to_log1p(values) if scale == "log1p" else values


def _scale_axis(fig: go.Figure, values: dict[str, np.ndarray], scale: Scale, title: str, axis: str = "x") -> None:
    update = fig.update_xaxes if axis == "x" else fig.update_yaxes
    update(title_text=title + (" (log scale, zeros kept at $0)" if scale == "log1p" else ""))
    if scale == "log1p":
        vmax = max((v.max() for v in values.values() if len(v)), default=1)
        update(**log1p_axis(vmax))


def histogram_figure(
    df: pd.DataFrame,
    variable: str,
    series: Sequence[SeriesStyle],
    pal: Palette,
    *,
    axis_title: str,
    bins: int = 30,
    layout: Literal["overlay", "side-by-side"] = "overlay",
    norm: Literal["percent", "count"] = "percent",
    scale: Scale = "linear",
    value_format: str = ",.1f",
) -> go.Figure:
    raw = _values(df, variable, series)
    shown = {k: _transform(v, scale) for k, v in raw.items()}
    edges = desc.shared_bin_edges(list(shown.values()), bins)
    centers = (edges[:-1] + edges[1:]) / 2
    left_raw = 10 ** edges[:-1] - 1 if scale == "log1p" else edges[:-1]
    right_raw = 10 ** edges[1:] - 1 if scale == "log1p" else edges[1:]
    overlay = layout == "overlay"
    # Filled overlays stay legible for two groups; with three or more the fills blend,
    # so overlaid histograms switch to step outlines (dashed for comparison groups).
    outlines = overlay and len(series) >= 3
    opacity = 0.75 if len(series) == 1 or not overlay else 0.6

    fig = go.Figure()
    for s in series:
        h = desc.histogram(pd.Series(shown[s.id]), edges)
        y = h["percent"] if norm == "percent" else h["count"]
        hover = (f"<b>{s.label}</b><br>%{{customdata[0]:{value_format}}} – %{{customdata[1]:{value_format}}}"
                 "<br>%{customdata[2]:,} people (%{customdata[3]:.1f}% of group)<extra></extra>")
        custom = np.column_stack([left_raw, right_raw, h["count"], h["percent"]])
        if outlines:
            fig.add_trace(go.Scatter(
                x=edges, y=np.append(y, y.iloc[-1]), name=s.label, mode="lines",
                line=dict(color=s.color, width=2, shape="hv", dash=s.dash),
                customdata=np.vstack([custom, custom[-1]]), hovertemplate=hover,
            ))
            continue
        fig.add_trace(go.Bar(
            x=centers, y=y, name=s.label, marker_color=s.color, opacity=opacity,
            width=np.diff(edges) if overlay else None,
            customdata=custom, hovertemplate=hover,
        ))
    base_layout(fig, pal)
    fig.update_layout(barmode="overlay" if overlay else "group", bargap=0 if overlay else 0.08)
    fig.update_yaxes(title_text="% of group" if norm == "percent" else "Count")
    _scale_axis(fig, raw, scale, axis_title)
    return fig


def density_figure(
    df: pd.DataFrame, variable: str, series: Sequence[SeriesStyle], pal: Palette, *,
    axis_title: str, scale: Scale = "linear", grid_points: int = 256,
) -> tuple[go.Figure, list[str]]:
    """Gaussian KDE per series. Returns the figure and labels of series that could not be estimated."""
    raw = _values(df, variable, series)
    shown = {k: _transform(v, scale) for k, v in raw.items()}
    nonempty = [v for v in shown.values() if len(v)]
    pooled = np.concatenate(nonempty) if nonempty else np.array([0.0])
    pad = 0.05 * (np.ptp(pooled) or 1)
    grid = np.linspace(pooled.min() - pad, pooled.max() + pad, grid_points)
    fig, skipped = go.Figure(), []
    for s in series:
        dens = desc.kde_curve(pd.Series(shown[s.id]), grid)
        if dens is None:
            skipped.append(s.label)
            continue
        fig.add_trace(go.Scatter(
            x=grid, y=dens, name=s.label, mode="lines", line=dict(color=s.color, width=2, dash=s.dash),
            hovertemplate=f"<b>{s.label}</b><br>density %{{y:.3g}}<extra></extra>",
        ))
    base_layout(fig, pal)
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(title_text="Density")
    _scale_axis(fig, raw, scale, axis_title)
    return fig, skipped


def ecdf_figure(
    df: pd.DataFrame, variable: str, series: Sequence[SeriesStyle], pal: Palette, *,
    axis_title: str, scale: Scale = "linear", value_format: str = ",.1f",
) -> go.Figure:
    raw = _values(df, variable, series)
    fig = go.Figure()
    for s in series:
        e = desc.ecdf(pd.Series(raw[s.id]))
        # Tied values form one vertical step: only its first and last points are needed to draw it.
        e = e[~e["x"].duplicated(keep="first") | ~e["x"].duplicated(keep="last")]
        fig.add_trace(go.Scatter(
            x=_transform(e["x"].to_numpy(), scale), y=e["F"], name=s.label, mode="lines",
            line=dict(color=s.color, width=2, shape="hv", dash=s.dash), customdata=e["x"],
            hovertemplate=f"<b>{s.label}</b><br>%{{y:.1%}} at or below %{{customdata:{value_format}}}<extra></extra>",
        ))
    base_layout(fig, pal)
    fig.update_yaxes(title_text="Share of group at or below value", tickformat=".0%", range=[0, 1.02])
    _scale_axis(fig, raw, scale, axis_title)
    return fig


def box_violin_figure(
    df: pd.DataFrame, variable: str, series: Sequence[SeriesStyle], pal: Palette, *,
    axis_title: str, kind: Literal["box", "violin"] = "box", scale: Scale = "linear",
) -> go.Figure:
    raw = _values(df, variable, series)
    fig = go.Figure()
    for s in series:
        common = dict(y=_transform(raw[s.id], scale), name=s.label, marker_color=s.color, line=dict(width=2))
        if kind == "violin":
            fig.add_trace(go.Violin(**common, box_visible=True, meanline_visible=True, points=False,
                                    spanmode="hard", hoveron="violins+kde"))
        else:
            fig.add_trace(go.Box(**common, boxmean=True, boxpoints="outliers", marker=dict(size=4, opacity=0.5)))
    base_layout(fig, pal)
    fig.update_layout(showlegend=False)
    _scale_axis(fig, raw, scale, axis_title, axis="y")
    return fig


def binary_figure(counts: pd.DataFrame, series: Sequence[SeriesStyle], pal: Palette, *, label: str) -> go.Figure:
    """Bars of the share with value 1 per series (from ``descriptives.binary_counts``)."""
    ones = counts[counts["value"] == 1].set_index("group_id")
    fig = go.Figure()
    for s in series:
        if s.id not in ones.index:
            continue
        row = ones.loc[s.id]
        fig.add_trace(go.Bar(
            x=[s.label], y=[row["proportion"]], name=s.label, marker_color=s.color,
            text=[f"{row['proportion']:.1%}"], textposition="outside", cliponaxis=False,
            customdata=[[row["count"], row["n"]]],
            hovertemplate=(f"<b>{s.label}</b><br>{label} = 1: %{{y:.1%}}"
                           "<br>%{customdata[0]:,} of %{customdata[1]:,}<extra></extra>"),
        ))
    base_layout(fig, pal, height=380)
    fig.update_layout(showlegend=False, bargap=0.35 if len(series) > 2 else 0.45)
    fig.update_yaxes(title_text=f"Share with {label} = 1", tickformat=".0%", range=[0, 1.08])
    return fig
