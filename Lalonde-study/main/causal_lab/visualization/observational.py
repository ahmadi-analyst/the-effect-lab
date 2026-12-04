"""Dot-and-whisker plot of the experimental benchmark and unadjusted observational estimates.

Draws precomputed results from ``analysis.observational``; no estimation happens here.
"""

from __future__ import annotations

import plotly.graph_objects as go

from causal_lab.analysis.observational import ComparisonEstimate, UnadjustedComparison
from causal_lab.visualization.theme import Palette, base_layout


def _usd(x: float) -> str:
    return f"−${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def _hover(row: ComparisonEstimate, cmp: UnadjustedComparison) -> str:
    r, level = row.result, f"{cmp.conf_level:.0%}"
    text = (f"<b>{cmp.treated_label} − {row.label}</b><br><i>{row.estimand_label}</i>"
            f"<br>Estimate: {_usd(r.estimate)} (SE {_usd(r.se)})"
            f"<br>{level} CI: {_usd(r.ci_low)} to {_usd(r.ci_high)}"
            f"<br>Mean treated: {_usd(r.treated.mean)} (N = {r.treated.n:,})"
            f"<br>Mean {row.label}: {_usd(r.control.mean)} (N = {r.control.n:,})")
    if row.discrepancy_result is not None:
        d = row.discrepancy_result
        text += (f"<br>Benchmark discrepancy: {_usd(d.estimate)}"
                 f"<br>  ({level} CI {_usd(d.ci_low)} to {_usd(d.ci_high)})")
    return text + "<extra></extra>"


def comparison_figure(cmp: UnadjustedComparison, pal: Palette) -> go.Figure:
    """Benchmark on top (diamond), observational estimates below (circles), dotted line at $0."""
    rows = cmp.rows
    names = [f"{r.label} ({r.result.control.n:,})" for r in rows]
    bench = cmp.benchmark.result.estimate
    fig = go.Figure()
    # Dotted $0 reference only; the benchmark is its own row (diamond), so it needs no line of its own.
    top = len(rows) - 1
    fig.add_shape(type="line", x0=0, x1=0, y0=-0.45, y1=top + 0.45, yref="y", layer="below",
                  line=dict(color=pal.reference, width=1, dash="dot"))
    groups = (("Experimental benchmark", [0], pal.single, "diamond"),
              ("Unadjusted observational", list(range(1, len(rows))), pal.control, "circle"))
    for legend, idx, color, symbol in groups:
        if not idx:
            continue
        sel = [rows[i] for i in idx]
        fig.add_trace(go.Scatter(
            x=[r.result.estimate for r in sel], y=[names[i] for i in idx], mode="markers", name=legend,
            marker=dict(size=13, color=color, symbol=symbol, line=dict(color=pal.surface, width=2)),
            error_x=dict(type="data", symmetric=False, array=[r.result.ci_high - r.result.estimate for r in sel],
                         arrayminus=[r.result.estimate - r.result.ci_low for r in sel],
                         color=color, thickness=2, width=8),
            hovertemplate=[_hover(r, cmp) for r in sel],
        ))
    lows = [r.result.ci_low for r in rows] + [0.0]
    highs = [r.result.ci_high for r in rows] + [0.0]
    pad = 0.08 * (max(highs) - min(lows) or 1)
    base_layout(fig, pal, height=140 + 52 * len(rows))
    fig.update_layout(margin=dict(l=8, r=16, t=56, b=8), legend=dict(y=1.08))
    fig.update_xaxes(range=[min(lows) - pad, max(highs) + pad], tickformat="$,.0f", showgrid=True,
                     gridcolor=pal.grid,
                     title_text=f"{cmp.treated_label} minus comparison group:<br>"
                                f"difference in mean {cmp.outcome} (1982 USD), {cmp.conf_level:.0%} CI")
    fig.update_yaxes(categoryorder="array", categoryarray=names[::-1], showgrid=False,
                     range=[-0.7, top + 0.7], zeroline=False)
    return fig
