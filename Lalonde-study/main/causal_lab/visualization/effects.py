"""Figures for experimental difference-in-means results."""

from __future__ import annotations

from collections.abc import Mapping

import plotly.graph_objects as go

from causal_lab.analysis.experimental import DiffInMeansResult
from causal_lab.visualization.theme import Palette, base_layout


def group_means_figure(results: Mapping[str, DiffInMeansResult], pal: Palette) -> go.Figure:
    """Treated and control mean outcome with t-based CIs, grouped by experimental sample."""
    first = next(iter(results.values()))
    level = f"{first.conf_level:.0%}"
    fig = go.Figure()
    for treat, name, color in ((1, "Treated", pal.treated), (0, "Randomized control", pal.control)):
        xs, ys, plus, minus, hover = [], [], [], [], []
        for sample, res in results.items():
            g = res.treated if treat else res.control
            xs.append(sample)
            ys.append(g.mean)
            plus.append(g.ci_high - g.mean)
            minus.append(g.mean - g.ci_low)
            hover.append(f"<b>{sample} · {name.lower()}</b><br>Mean: ${g.mean:,.0f}"
                         f"<br>{level} CI: ${g.ci_low:,.0f} – ${g.ci_high:,.0f}<br>N = {g.n:,}")
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers", name=name, offsetgroup=name,
            marker=dict(size=14, color=color, symbol="circle" if treat else "diamond", line=dict(color=pal.surface, width=2)),
            error_y=dict(type="data", symmetric=False, array=plus, arrayminus=minus, color=color, thickness=2, width=10),
            hovertext=hover, hoverinfo="text",
        ))
    base_layout(fig, pal, height=380)
    fig.update_layout(scattermode="group", scattergap=0.6)
    fig.update_yaxes(title_text=f"Mean {first.outcome} (USD), {level} CI", tickformat="$,.0f", rangemode="tozero")
    return fig


def estimate_figure(results: Mapping[str, DiffInMeansResult], pal: Palette) -> go.Figure:
    """Each sample's estimate with its CI on a horizontal axis centered on zero."""
    first = next(iter(results.values()))
    level = f"{first.conf_level:.0%}"
    span = max(max(abs(r.ci_low), abs(r.ci_high)) for r in results.values()) * 1.25 or 1
    names = list(results)[::-1]
    fig = go.Figure()
    fig.add_vline(x=0, line=dict(color=pal.reference, width=1, dash="dot"),
                  annotation_text="no difference", annotation_position="top")
    for name in names:
        r = results[name]
        fig.add_trace(go.Scatter(
            x=[r.estimate], y=[name], mode="markers",
            marker=dict(size=14, color=pal.single, symbol="diamond", line=dict(color=pal.surface, width=2)),
            error_x=dict(type="data", symmetric=False, array=[r.ci_high - r.estimate],
                         arrayminus=[r.estimate - r.ci_low], color=pal.single, thickness=2, width=10),
            hovertemplate=(f"<b>{name}</b><br>Estimate: ${r.estimate:,.0f}<br>SE: ${r.se:,.0f}"
                           f"<br>{level} CI: ${r.ci_low:,.0f} – ${r.ci_high:,.0f}<extra></extra>"),
        ))
    base_layout(fig, pal, height=150 + 60 * len(results))
    fig.update_layout(showlegend=False, margin=dict(l=8, r=8, t=36, b=8))
    fig.update_xaxes(range=[-span, span], tickformat="$,.0f", showgrid=True, gridcolor=pal.grid,
                     title_text=f"Treated − control difference<br>in mean {first.outcome} (USD), {level} CI")
    fig.update_yaxes(showgrid=False)
    return fig
