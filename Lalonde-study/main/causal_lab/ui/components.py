"""Reusable Streamlit pieces: dataset workspace, summary bars, plots and explanations.

The dataset selection lives in the main area of each lab and is shared across
labs through a session-wide copy (``WS_SOURCES`` / ``WS_GROUPS``). Each page
renders its own widgets (page-prefixed keys) initialized from that copy, and
widget callbacks write changes back to it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from causal_lab.config import ENV_VAR, resolve_data_dir
from causal_lab.data import (
    EXPERIMENTAL_SOURCES,
    MAX_GROUPS,
    SOURCES,
    DataLoadError,
    Selection,
    SeriesSpec,
    SourceData,
    assemble,
    get_source,
    load_source,
    make_selection,
)
from causal_lab.data.schema import VARIABLES
from causal_lab.visualization.distributions import Scale, density_figure
from causal_lab.visualization.theme import PLOTLY_CONFIG, Palette, SeriesStyle, palette, series_styles

WS_SOURCES = "ws_sources"
WS_GROUPS = "ws_groups"
DEFAULT_SOURCES = ("nsw",)
GROUP_OPTIONS = {"Treated": (1,), "Control": (0,), "Both": (1, 0)}
OBS_ROWS = (("cps", "cps2", "cps3"), ("psid", "psid2", "psid3"))


# ---------------------------------------------------------------- state & data
def init_state() -> None:
    st.session_state.setdefault(WS_SOURCES, list(DEFAULT_SOURCES))
    st.session_state.setdefault(WS_GROUPS, {k: "Both" for k in EXPERIMENTAL_SOURCES})


def data_dir() -> Path:
    return resolve_data_dir()


def _file_stamp(path: Path) -> int | None:
    return path.stat().st_mtime_ns if path.exists() else None


def data_stamps(source_keys) -> tuple:
    """Data directory plus each file's modification time: part of cache keys so replaced files are reloaded."""
    directory = data_dir()
    return (str(directory), *(_file_stamp(directory / SOURCES[k].filename) for k in source_keys))


@st.cache_data(show_spinner="Loading data…", max_entries=16)
def _load(source_key: str, directory: str, stamp: int | None) -> SourceData:
    del stamp  # part of the cache key only, so replaced files are reloaded
    return load_source(get_source(source_key), Path(directory))


def load(source_key: str) -> SourceData:
    """Load one source file, or stop the page with an explanation."""
    directory = data_dir()
    src = get_source(source_key)
    try:
        return _load(source_key, str(directory), _file_stamp(directory / src.filename))
    except DataLoadError as exc:
        st.error(f"**{src.short} could not be loaded.** {exc}", icon=":material/error:")
        for issue in exc.report.errors:
            st.markdown(f"- `{issue.source}`: {issue.message}" if issue.source else f"- {issue.message}")
        st.caption(f"Data directory: `{directory}`. Set `{ENV_VAR}` or `causal_lab.toml` to change it.")
        st.stop()


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:  # pragma: no cover - older runtimes
        return False


def pal() -> Palette:
    return palette(is_dark())


def var_label(name: str) -> str:
    v = VARIABLES.get(name)
    return f"{v.label} ({name})" if v else name


# ------------------------------------------------------------------- workspace
@dataclass(frozen=True)
class Workspace:
    selection: Selection
    sources: dict[str, SourceData]
    specs: list[SeriesSpec]
    styles: list[SeriesStyle]
    data: pd.DataFrame
    main: DeltaGenerator  # right-hand panel: page content goes here
    cache_key: tuple  # identifies the data: series ids plus the stamp of each source file

    @property
    def labels(self) -> dict[str, str]:
        return {s.id: s.label for s in self.specs}

    def style(self, series_id: str) -> SeriesStyle:
        return next(s for s in self.styles if s.id == series_id)


def _cost(source: str, groups: dict[str, str]) -> int:
    """Group slots a selected file uses: 2 for an experimental file with Both, else 1."""
    return len(GROUP_OPTIONS[groups.get(source, "Both")]) if source in EXPERIMENTAL_SOURCES else 1


def _used(chosen: list[str], groups: dict[str, str]) -> int:
    return sum(_cost(k, groups) for k in chosen)


def _normalize(chosen: list[str], groups: dict[str, str]) -> None:
    """Bring a stored selection within MAX_GROUPS: first narrow Both to Treated, then drop files."""
    for key in reversed(list(chosen)):
        if _used(chosen, groups) <= MAX_GROUPS:
            return
        if key in EXPERIMENTAL_SOURCES and groups.get(key, "Both") == "Both":
            groups[key] = "Treated"
    while _used(chosen, groups) > MAX_GROUPS:
        chosen.pop()


def _toggle_source(source: str, widget_key: str) -> None:
    chosen: list[str] = st.session_state[WS_SOURCES]
    groups: dict[str, str] = st.session_state[WS_GROUPS]
    if not st.session_state[widget_key]:
        if source in chosen:
            chosen.remove(source)
        return
    free = MAX_GROUPS - _used(chosen, groups)
    if source in EXPERIMENTAL_SOURCES and _cost(source, groups) > free >= 1:
        groups[source] = "Treated"
        st.toast(f"Only {free} group slot left, so {SOURCES[source].short} starts with Treated. "
                 "You can switch it to Control.", icon=":material/info:")
    if _cost(source, groups) <= free and source not in chosen:
        chosen.append(source)
    else:
        st.session_state[widget_key] = False


def _set_groups(source: str, widget_key: str) -> None:
    chosen: list[str] = st.session_state[WS_SOURCES]
    groups: dict[str, str] = st.session_state[WS_GROUPS]
    new, old = st.session_state[widget_key] or "Both", groups.get(source, "Both")
    if _used(chosen, groups) - _cost(source, groups) + len(GROUP_OPTIONS[new]) > MAX_GROUPS:
        st.session_state[widget_key] = old  # revert: Both would exceed the limit
        st.toast(f"Both counts as 2 groups. Untick another dataset first (maximum {MAX_GROUPS} groups).",
                 icon=":material/block:")
        return
    groups[source] = new


def dataset_picker(page: str) -> Selection:
    """Vertical checkbox list; at most ``MAX_GROUPS`` groups, where Treated + Control counts as 2."""
    chosen: list[str] = st.session_state[WS_SOURCES]
    groups: dict[str, str] = st.session_state[WS_GROUPS]
    _normalize(chosen, groups)
    used = _used(chosen, groups)
    full = used >= MAX_GROUPS

    def box(key: str) -> None:
        src = SOURCES[key]
        wkey = f"{page}_ds_{key}"
        st.session_state[wkey] = key in chosen  # the session-wide selection is authoritative
        st.checkbox(src.short, key=wkey, disabled=full and key not in chosen,
                    on_change=_toggle_source, args=(key, wkey), help=f"{src.name}. {src.description}")

    with st.container(border=True, height="stretch", gap="xsmall"):
        st.markdown("**Datasets**")
        st.caption(f"Up to {MAX_GROUPS} groups · {used} of {MAX_GROUPS} used. Treated + Control counts as 2.")

        st.caption(":material/science: Experimental (randomized)")
        for key in EXPERIMENTAL_SOURCES:
            box(key)
            if key in chosen:
                gkey = f"{page}_grp_{key}"
                st.session_state[gkey] = groups.get(key, "Both")
                # A dropdown fits the narrow column; "Both" shows that it uses two slots.
                st.selectbox(
                    f"{SOURCES[key].short} groups", list(GROUP_OPTIONS), key=gkey, label_visibility="collapsed",
                    format_func=lambda g: "Both (2 groups)" if g == "Both" else f"{g} only",
                    on_change=_set_groups, args=(key, gkey),
                )
        for row in OBS_ROWS:
            label = "CPS-SSA" if row[0].startswith("cps") else "PSID"
            st.caption(f":material/travel_explore: Observational · {label}")
            for key in row:
                box(key)
        if full:
            st.caption(f"All {MAX_GROUPS} group slots used. Untick a dataset or narrow Both to free one.")

    return make_selection(chosen, {k: GROUP_OPTIONS[groups.get(k, "Both")] for k in chosen if k in EXPERIMENTAL_SOURCES})


def _swatch(style: SeriesStyle, n: int | None = None) -> str:
    border = "2px dashed" if style.dashed else "2px solid"
    fill = "transparent" if style.dashed else style.color
    return (f'<span style="display:inline-flex;align-items:center;gap:6px;margin-right:14px;white-space:nowrap">'
            f'<span style="width:12px;height:12px;border-radius:3px;border:{border} {style.color};background:{fill}"></span>'
            f'<span style="font-size:0.9rem">{style.label}{"" if n is None else f" ({n:,})"}</span></span>')


def summary_bars(ws: Workspace) -> None:
    """One bar per selected dataset: name, n (selected groups), control-source type and series swatches."""
    st.subheader("Selected datasets", anchor=False)
    for key in ws.selection.ordered_sources:
        src = SOURCES[key]
        frame = ws.sources[key].frame
        picked = ws.selection.groups_for(key)
        series = [s for s in ws.specs if s.source == key]
        n_sel = int(frame["treat"].isin(picked).sum())
        with st.container(border=True, gap="small"):
            st.markdown(f"**{src.short}** · {src.name}")
            # n, control-source type and color key (with group sizes) on one wrapping line.
            with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
                st.markdown(f"**n = {n_sel:,}**", width="content")
                st.badge(src.control_source, color="green" if src.is_experimental else "orange",
                         icon=":material/science:" if src.is_experimental else ":material/travel_explore:")
                st.html("".join(_swatch(ws.style(s.id), int((frame["treat"] == s.treat).sum())) for s in series),
                        width="content")


LEFT_RATIO = (1.3, 4)  # picker column : main panel


def workspace(page: str, title: str, question: str, icon: str, *, min_series: int = 1) -> Workspace:
    """Split the main area into a left dataset-picker column and a right content panel.

    The header is drawn before any data is loaded, so it also shows on an empty selection.
    Pages put everything inside ``with ws.main:`` and call ``summary_bars(ws)`` last,
    so the dataset info sits at the bottom and plots/tabs stay at the top.
    """
    left, main = st.columns(LEFT_RATIO, gap="medium")
    with left:
        selection = dataset_picker(page)
    with main:
        page_header(title, question, icon)
        if not selection.sources:
            st.info("Select at least one dataset in the panel on the left.", icon=":material/touch_app:")
            st.stop()
        sources = {k: load(k) for k in selection.ordered_sources}
        specs = selection.series()
        directory = data_dir()
        key = (str(directory), *(s.id for s in specs),
               *(_file_stamp(directory / src.source.filename) for src in sources.values()))
        ws = Workspace(selection, sources, specs, series_styles(specs, is_dark()), assemble(sources, specs), main, key)
        if len(specs) < min_series:
            st.info(f"This lab compares groups: select datasets/groups that give at least {min_series} groups "
                    f"(currently {len(specs)}).", icon=":material/touch_app:")
            summary_bars(ws)
            st.stop()
    return ws


# ------------------------------------------------------------------ components
def page_header(title: str, question: str, icon: str | None = None) -> None:
    st.title(title, icon=icon, anchor=False)
    st.caption(question)


@st.cache_data(show_spinner=False, max_entries=64)
def cached_density(_df: pd.DataFrame, cache_key: tuple, variable: str, shown: list[SeriesStyle], pal: Palette,
                   axis_title: str, scale: Scale) -> tuple[go.Figure, list[str]]:
    """KDE figure cached by ``cache_key`` (data identity); ``_df`` itself is not hashed."""
    return density_figure(_df, variable, shown, pal, axis_title=axis_title, scale=scale)


def show_plot(fig: go.Figure, key: str, alt: str) -> None:
    st.plotly_chart(fig, key=key, config=PLOTLY_CONFIG, width="stretch", alt=alt)


def concept_section(concept: str, assumptions: str, interpretation: str, expanded: bool = False) -> None:
    with st.expander("Concept · Assumptions · Interpretation", expanded=expanded, icon=":material/school:"):
        a, b, c = st.tabs(["Concept", "Assumptions", "Interpretation"])
        a.markdown(concept)
        b.markdown(assumptions)
        c.markdown(interpretation)


def method_explainer(question: str, training: str, result: str, math: Callable[[], None]) -> None:
    """"Understanding this method" panel: three plain-language answers, formulas in a collapsible section."""
    with st.container(border=True, gap="small"):
        st.markdown(":material/school: **Understanding this method**")
        cols = st.columns(3, gap="medium")
        for col, (title, icon, text) in zip(cols, (("Main question", ":material/help:", question),
                                                   ("Training data", ":material/dataset:", training),
                                                   ("Main result", ":material/target:", result))):
            col.markdown(f"{icon} **{title}**")
            col.markdown(text)
        with st.expander("Mathematical explanation", icon=":material/functions:"):
            math()


def csv_download(df: pd.DataFrame, label: str, file_name: str, key: str) -> None:
    # Passing a callable means the CSV is built only when the button is clicked.
    to_csv: Callable[[], bytes] = lambda: df.to_csv(index=False).encode("utf-8")
    st.download_button(label, to_csv, file_name=file_name, mime="text/csv",
                       key=key, icon=":material/download:", on_click="ignore")


def render_placeholder(phase: int, title: str, description: str, bullets: list[str]) -> None:
    page_header(title, description)
    st.warning(f"Planned for **Phase {phase}**. Not active yet.", icon=":material/construction:")
    st.markdown("\n".join(f"- {b}" for b in bullets))
