"""Love-style dot plot of standardized mean differences against one reference group."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from causal_lab.visualization.theme import Palette, SeriesStyle, base_layout

SYMBOLS = ("circle", "diamond", "square", "triangle-up", "x")


def love_plot(
    table: pd.DataFrame,
    comparisons: Sequence[SeriesStyle],
    pal: Palette,
    *,
    labels: Mapping[str, str],
    reference_label: str,
    threshold: float = 0.1,
    absolute: bool = False,
) -> go.Figure:
    """One dot per (comparison, variable) from ``analysis.balance.balance_table``; band = ±threshold."""
    # Variables without any SMD (e.g. re74 when the reference is original NSW) get no empty row.
    variables = [v for v in dict.fromkeys(table["variable"]) if table.loc[table["variable"] == v, "smd"].notna().any()]
    y_labels = [labels.get(v, v) for v in variables][::-1]  # first variable on top
    t = table.assign(x=table["abs_smd"] if absolute else table["smd"])
    finite = t["x"].dropna()
    xmax = max(float(finite.abs().max()) if len(finite) else 0, threshold) * 1.15

    fig = go.Figure()
    fig.add_vrect(x0=0 if absolute else -threshold, x1=threshold, fillcolor=pal.band, line_width=0, layer="below")
    fig.add_vline(x=0, line=dict(color=pal.reference, width=1))
    n = len(comparisons)
    for i, s in enumerate(comparisons):
        rows = t[(t["comparison_id"] == s.id) & t["x"].notna()]
        # Small vertical offsets keep overlapping dots of different comparisons visible.
        offset = (i - (n - 1) / 2) * 0.18 if n > 1 else 0.0
        ypos = [y_labels.index(labels.get(v, v)) + offset for v in rows["variable"]]

        def fmt(v: float, binary: bool) -> str:
            return f"{v:.1%}" if binary else f"{v:,.2f}"

        hover = [
            f"<b>{labels.get(r.variable, r.variable)}</b><br>{reference_label}: {fmt(r.mean_ref, r.binary)}"
            f"<br>{s.label}: {fmt(r.mean_cmp, r.binary)}<br>SMD: {r.smd:+.3f}"
            + ("" if np.isnan(r.variance_ratio) else f"<br>Variance ratio: {r.variance_ratio:.2f}")
            for r in rows.itertuples()
        ]
        fig.add_trace(go.Scatter(
            x=rows["x"], y=ypos, mode="markers", name=s.label,
            marker=dict(size=11, color=s.color, symbol=SYMBOLS[i % len(SYMBOLS)], line=dict(color=pal.surface, width=2)),
            hovertext=hover, hoverinfo="text",
        ))
    base_layout(fig, pal, height=max(280, 46 * len(variables) + 110))
    fig.update_layout(showlegend=n > 1)
    fig.update_xaxes(
        title_text=("|SMD|" if absolute else f"SMD<br>(← comparison higher · {reference_label} higher →)"),
        range=[0 if absolute else -xmax, xmax], showgrid=True, gridcolor=pal.grid,
    )
    fig.update_yaxes(tickvals=list(range(len(y_labels))), ticktext=y_labels, showgrid=False,
                     range=[-0.6, len(y_labels) - 0.4])
    return fig
