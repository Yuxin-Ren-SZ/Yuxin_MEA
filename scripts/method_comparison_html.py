#!/usr/bin/env python3
"""Interactive Plotly page comparing burst-classification methods across wells.

Presentation only — the computation lives in ``render_method_comparison.py`` and
arrives here as a list of ``WellResult``. Both this page and the per-well
matplotlib PNGs are driven from that one computation, so they cannot disagree.

Page structure
--------------
1. **Overview matrix** — wells (rows, grouped by category) x methods (columns),
   cell coloured by a metric you pick from a dropdown. This is the
   compare-everything-at-once view; clicking a row loads that well below.
2. **Per-well detail** — three linked figures: a full-length view (classification
   lanes, spike raster, ranking signal), a zoom on the densest burst window, and
   a row of UMAP panels, one per method plus cluster ids and local intrinsic
   dimension.
3. **Brushing** — box-select or zoom on either time figure and every UMAP panel
   highlights exactly the bins in that window. This answers "where in the
   embedding does this stretch of time sit", which is the question the
   trajectory work keeps running into.

Two Plotly traps this works around
----------------------------------
*Layout images are not traces.* A dropdown's ``visible`` mask cannot hide a
layout image, so the naive "put all 100 wells in one figure and toggle" approach
leaves every raster painted on top of the others
(``plot_gate_changes.py:206`` documents the same problem).

*Trace count.* 100 wells x ~12 traces is ~1200 traces, which makes the initial
render crawl.

Both are avoided the same way: the per-well data is embedded once as a JSON
blob, and JS rebuilds only the selected well with ``Plotly.react``. Custom JS is
required for the brushing anyway.
"""
from __future__ import annotations

import base64
import io
import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import plotly.graph_objects as go
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from plotly.subplots import make_subplots

logger = logging.getLogger("method_compare.html")

# --- size budget ------------------------------------------------------------
# The whole page is one file, so every constant here is a direct multiplier on
# its size at 100 wells. Tune these first if the page gets unwieldy.
MAX_EMBED_BINS = 5000      # UMAP points kept per well  (~90 KB/well)
MAX_SIGNAL_PTS = 2500      # ranking-signal points after max-pooling
RASTER_LO_W = 1200         # embedded full-length raster width, px
RASTER_LO_ZOOM_W = 900     # embedded zoom raster width, px
RASTER_HI_DPI = 500        # sibling on-demand rasters
RASTER_HI_W_IN = 16.0      # inches; 16 x 500 = 8000 px wide

# Palette. Method colours are local (they name methods, not experimental groups);
# the neutrals come from the report style module so the page matches the figures.
from report.report_style import INK, MUTED, UMAP_REST_GREY  # noqa: E402

# The 2x2 is colour-coded by factor: warm = manual thresholds, cool = null-derived;
# the darker shade of each pair carries the ID gate.
METHOD_COLORS = {
    "pre_gate": "#b9bfc9",       # diagnostic only — not shipped output
    "shipped": "#7f8c9b",        # production incumbent (eps=0)
    "eps": "#e8a86b",            # manual thresholds
    "eps+ID": "#c44e52",         # manual + ID gate
    "eps+auto": "#7fc4a0",       # null-derived thresholds
    "eps+ID+auto": "#2a7f62",    # null-derived + ID gate
    "eps+ID+vel": "#937860",
    "flasc": "#8172b3",
}
# Fixed left-to-right order everywhere, so the eye compares the same columns.
ARM_ORDER = ["pre_gate", "shipped", "eps", "eps+ID", "eps+auto", "eps+ID+auto",
             "eps+ID+vel", "flasc"]
CATEGORY_COLORS = {
    "no_contrast": "#d1495b",
    "silent": "#9aa4b1",
    "over_detect": "#d1495b",
    "flicker": "#e8a020",
    "fragmented": "#0072b2",
    "typical": "#3a3a3a",
}
SELECT_COLOR = "#111111"

METRICS = [
    ("pop_contrast", "population contrast (MAD) — non-circular"),
    ("hot_coverage", "hot-bin coverage (recall) — the counterweight"),
    ("hot_purity", "hot-bin purity (precision)"),
    ("burst_pct", "% of bins labelled burst"),
    ("n_events", "event count"),
    ("med_run", "median event length (bins)"),
    ("n_selected", "clusters selected as burst"),
    ("n_clusters", "HDBSCAN clusters"),
    ("recall_hi_circular", "recall on post_frac>0.5 (CIRCULAR — context only)"),
]


# ---------------------------------------------------------------------------
# Raster rendering
# ---------------------------------------------------------------------------


def render_raster_png(spike_times: dict, x0: float, x1: float, *,
                      w_px: int = 1200, h_px: int = 420, dpi: int = 100) -> bytes:
    """Spikes in [x0, x1] -> transparent PNG bytes.

    Forked from ``plot_gate_changes._render_raster_bytes`` with an x-window
    argument, which that version lacks (it hardcodes ``set_xlim(0, tmax)``) and
    which the zoom panel needs. Uses the Figure/FigureCanvasAgg object API rather
    than pyplot — pyplot's global figure registry is not concurrency-safe, as
    ``analysis/raster_image.py`` explains.

    Not using ``plot_gate_changes.raster_cached``: it re-loads spikes from disk
    on a miss, and its cache key omits the render resolution, so a low-res entry
    would be served for a high-res request.
    """
    fig = Figure(figsize=(w_px / dpi, h_px / dpi), dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    units = sorted(spike_times.items(), key=lambda kv: -len(np.asarray(kv[1])))
    # Marker size scales with the pixel height per unit lane, so a 500-dpi render
    # gets proportionally larger ticks instead of invisible hairlines.
    px_per_unit = h_px / max(len(units), 1)
    ms = float(np.clip(px_per_unit * 0.55, 0.5, 14.0))
    lw = float(np.clip(w_px / 2500.0, 0.3, 3.0))
    for row, (_uid, times) in enumerate(units):
        arr = np.asarray(times, dtype=float)
        arr = arr[(arr >= x0) & (arr <= x1)]
        if arr.size:
            ax.scatter(arr, np.full(arr.shape, row), s=ms, marker="|",
                       linewidths=lw, c="#161b22", rasterized=True)
    n_units = max(len(units), 1)
    ax.set_ylim(-0.5, n_units - 0.5)
    ax.set_xlim(x0, x1 if x1 > x0 else x0 + 1.0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, transparent=True)
    return buf.getvalue()


def _data_uri(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


# ---------------------------------------------------------------------------
# Payload
# ---------------------------------------------------------------------------


def _subsample_idx(n: int, cap: int) -> np.ndarray:
    if n <= cap:
        return np.arange(n)
    return np.linspace(0, n - 1, cap).astype(int)


def _maxpool(y: np.ndarray, cap: int) -> np.ndarray:
    """Downsample by taking the max of each block.

    Max, not mean: these are burst signals, and averaging flattens exactly the
    brief peaks the whole comparison is about.
    """
    n = len(y)
    if n <= cap:
        return y
    k = int(np.ceil(n / cap))
    pad = (-n) % k
    yy = np.concatenate([y, np.full(pad, y[-1])]) if pad else y
    return yy.reshape(-1, k).max(axis=1)


def _spans(mask: np.ndarray, t: np.ndarray) -> list[list[float]]:
    """Contiguous True runs as [start_time, end_time] pairs."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    last = len(t) - 1
    return [[round(float(t[a]), 3), round(float(t[min(b, last)]), 3)]
            for a, b in zip(s, e)]


def build_well_payload(res, out_dir: Path, hires: bool) -> dict:
    """One well -> JSON-serialisable dict.

    Every array here is *indexed down* from a full-length array; nothing is
    recomputed on the subsample. Local ID in particular is estimated on the full
    5-D embedding with a fixed kNN count, so thinning the bins first would change
    the values rather than just the resolution.
    """
    w = res.well
    t = w.t_centers
    keep = _subsample_idx(len(t), MAX_EMBED_BINS)
    z0, z1 = res.zoom
    tmax = float(t[-1])

    base_labels = next((m.labels for m in res.methods if m.name == "baseline"),
                       res.methods[0].labels)

    masks: dict[str, list[int]] = {}
    spans: dict[str, list[list[float]]] = {}
    metrics: dict[str, dict] = {}
    for m in res.methods:
        sub = m.mask[keep]
        masks[m.name] = np.where(sub)[0].astype(int).tolist()
        spans[m.name] = _spans(m.mask, t)
        runs = np.diff(np.r_[0, m.mask.astype(int), 0])
        starts = np.where(runs == 1)[0]
        ends = np.where(runs == -1)[0]
        lens = ends - starts
        metrics[m.name] = {
            "burst_pct": round(100.0 * float(m.mask.mean()), 2),
            "n_events": int(lens.size),
            "med_run": int(np.median(lens)) if lens.size else 0,
            "n_clusters": int(m.n_clusters),
            "n_selected": int(m.n_selected),
            "note": m.note,
        }

    # --- rasters ----------------------------------------------------------
    raster_lo = raster_zoom_lo = None
    hi_full = hi_zoom = None
    n_units = len(res.spike_times) if res.spike_times else 1
    if res.spike_times:
        raster_lo = _data_uri(render_raster_png(
            res.spike_times, 0.0, tmax, w_px=RASTER_LO_W, h_px=420))
        raster_zoom_lo = _data_uri(render_raster_png(
            res.spike_times, z0, z1, w_px=RASTER_LO_ZOOM_W, h_px=380))
        if hires:
            rd = out_dir / "rasters"
            rd.mkdir(parents=True, exist_ok=True)
            hi_w = int(RASTER_HI_W_IN * RASTER_HI_DPI)
            for tag, (a, b), h_in in (("full", (0.0, tmax), 4.5),
                                      ("zoom", (z0, z1), 4.0)):
                png = render_raster_png(res.spike_times, a, b, w_px=hi_w,
                                        h_px=int(h_in * RASTER_HI_DPI),
                                        dpi=RASTER_HI_DPI)
                (rd / f"{res.name}.{tag}.png").write_bytes(png)
            hi_full = f"rasters/{res.name}.full.png"
            hi_zoom = f"rasters/{res.name}.zoom.png"

    part = (w.X[:, w.feature_names.index("participation")]
            if "participation" in w.feature_names else np.zeros(len(t)))
    sig_t = _maxpool(t, MAX_SIGNAL_PTS)

    return {
        "name": res.name,
        "category": res.meta.get("category", "?"),
        "subtitle": (f"{res.meta.get('sample_id')}/{res.meta.get('date')}/"
                     f"{res.meta.get('plate')}/{res.meta.get('run_id')}  ·  "
                     f"{len(t)} bins @ {w.bin_size*1000:.0f} ms  ·  {n_units} units"),
        "tmax": round(tmax, 2),
        "z0": round(float(z0), 2), "z1": round(float(z1), 2),
        "n_units": int(n_units),
        "t": [round(float(x), 2) for x in t[keep]],
        "ex": [round(float(x), 3) for x in res.E2[keep, 0]],
        "ey": [round(float(x), 3) for x in res.E2[keep, 1]],
        "clusters": [int(c) for c in base_labels[keep]],
        "idv": [round(float(x), 2) for x in res.id_emb[keep]],
        "sig_t": [round(float(x), 2) for x in sig_t],
        "sig_rank": [round(float(x), 3) for x in _maxpool(w.rank_values, MAX_SIGNAL_PTS)],
        "sig_part": [round(float(x), 3) for x in _maxpool(part, MAX_SIGNAL_PTS)],
        "masks": masks,
        "spans": spans,
        "metrics": metrics,
        "raster_lo": raster_lo,
        "raster_zoom_lo": raster_zoom_lo,
        "raster_hi": hi_full,
        "raster_zoom_hi": hi_zoom,
    }


# ---------------------------------------------------------------------------
# Overview figure
# ---------------------------------------------------------------------------


def build_headline(all_rows: list[dict], index_df, methods: list[str]) -> go.Figure:
    """The decision table: does keeping a hyperparameter earn its keep?

    Two columns carry the answer. On wells whose burst calls show no
    population-firing elevation, the right output is *zero events* — so
    "% correctly silent" is a specificity measure. On wells with clear elevation
    the right output is *some events* — "% correctly firing" is sensitivity. A
    method must win both; either alone is trivially gamed by always saying yes or
    always saying no.
    """
    import pandas as pd
    df = pd.DataFrame(all_rows)
    cat = dict(zip(index_df["name"], index_df["category"])) if "name" in index_df else {}
    df["cat"] = df["well"].map(cat)
    noise = df[df.cat == "no_contrast"]
    real = df[(df.cat != "no_contrast") & (df.pop_contrast >= 3)]

    rows = []
    for m in methods:
        n, r = noise[noise.method == m], real[real.method == m]
        rows.append(dict(
            method=m,
            spec=100.0 * float((n.n_events == 0).mean()) if len(n) else float("nan"),
            sens=100.0 * float((r.n_events > 0).mean()) if len(r) else float("nan"),
            contrast=float(df[df.method == m].pop_contrast.median()),
            coverage=float(df[df.method == m].hot_coverage.median()),
            events=float(df[df.method == m].n_events.median()),
        ))
    t = pd.DataFrame(rows)

    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.09,
                        subplot_titles=(
                            f"correctly SILENT on no-contrast wells (n={noise.well.nunique()})",
                            f"correctly FIRING on real wells (n={real.well.nunique()})",
                            "median contrast (bar) vs coverage (dot)"))
    cols = [METHOD_COLORS.get(m, "#333") for m in t.method]
    fig.add_trace(go.Bar(x=t.method, y=t.spec, marker_color=cols, showlegend=False,
                         text=[f"{v:.0f}%" for v in t.spec], textposition="outside",
                         hovertemplate="%{x}<br>%{y:.1f}%<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Bar(x=t.method, y=t.sens, marker_color=cols, showlegend=False,
                         text=[f"{v:.0f}%" for v in t.sens], textposition="outside",
                         hovertemplate="%{x}<br>%{y:.1f}%<extra></extra>"), row=1, col=2)
    fig.add_trace(go.Bar(x=t.method, y=t.contrast, marker_color=cols, showlegend=False,
                         hovertemplate="%{x}<br>contrast %{y:.2f}<extra></extra>"), row=1, col=3)
    fig.add_trace(go.Scatter(x=t.method, y=t.coverage, mode="markers", yaxis="y4",
                             marker=dict(size=11, color=INK, symbol="diamond"),
                             showlegend=False,
                             hovertemplate="%{x}<br>coverage %{y:.2f}<extra></extra>"),
                  row=1, col=3)
    fig.update_yaxes(range=[0, 112], ticksuffix="%", row=1, col=1)
    fig.update_yaxes(range=[0, 112], ticksuffix="%", row=1, col=2)
    fig.update_yaxes(title_text="contrast (MAD)", row=1, col=3)
    fig.update_layout(
        template="plotly_white", height=390, font=dict(color=INK),
        margin=dict(l=50, r=60, t=96, b=90),
        title=dict(text="Do the kept hyperparameters earn their keep?",
                   x=0.0, xanchor="left", font=dict(size=16, color=INK)),
        yaxis4=dict(overlaying="y3", side="right", range=[0, 1],
                    title="hot-bin coverage", showgrid=False),
    )
    fig.update_xaxes(tickangle=-25, tickfont=dict(size=10))
    return fig


def build_overview(all_rows: list[dict], methods: list[str]) -> go.Figure:
    """wells x methods heatmap, one frame per metric, switched by a dropdown."""
    import pandas as pd
    df = pd.DataFrame(all_rows)
    order = (df[["well", "category"]].drop_duplicates()
             .assign(_c=lambda d: d["category"].map(
                 {c: i for i, c in enumerate(CATEGORY_COLORS)}))
             .sort_values(["_c", "well"]))
    wells = order["well"].tolist()
    cats = order["category"].tolist()

    fig = go.Figure()
    for k, (metric, label) in enumerate(METRICS):
        piv = (df.pivot_table(index="well", columns="method", values=metric,
                              aggfunc="first")
               .reindex(index=wells, columns=methods))
        fig.add_trace(go.Heatmap(
            z=piv.values, x=methods, y=wells, colorscale="Viridis",
            visible=(k == 0), colorbar=dict(title=dict(text=label, side="right"),
                                            thickness=12),
            hovertemplate="%{y}<br>%{x}<br>" + label + ": %{z}<extra></extra>",
            name=metric,
        ))

    fig.update_layout(
        template="plotly_white",
        height=max(520, 16 * len(wells) + 190),
        margin=dict(l=230, r=30, t=96, b=40),
        title=dict(text=f"Overview — {len(wells)} wells x {len(methods)} methods "
                        "· click a row to load that well below",
                   x=0.0, xanchor="left", font=dict(size=15, color=INK)),
        font=dict(color=INK),
        updatemenus=[dict(
            type="dropdown", x=0.0, y=1.055, xanchor="left", yanchor="bottom",
            buttons=[dict(label=label, method="update",
                          args=[{"visible": [i == k for i in range(len(METRICS))]}])
                     for k, (_m, label) in enumerate(METRICS)],
        )],
    )
    fig.update_yaxes(tickfont=dict(size=8), autorange="reversed")
    fig.update_xaxes(side="top", tickfont=dict(size=10))

    # Category colour strip down the left, drawn in paper-free axis coords so it
    # tracks the reversed y-axis.
    for i, c in enumerate(cats):
        fig.add_shape(type="rect", xref="paper", yref="y",
                      x0=-0.012, x1=-0.004, y0=i - 0.5, y1=i + 0.5,
                      fillcolor=CATEGORY_COLORS.get(c, "#999999"),
                      line=dict(width=0), layer="above")
    return fig


# ---------------------------------------------------------------------------
# Detail figure skeletons (JS fills the data per well)
# ---------------------------------------------------------------------------


def _empty_scatter(name: str, color: str, **kw) -> go.Scatter:
    return go.Scatter(x=[], y=[], name=name, mode="lines",
                      line=dict(color=color, width=1), **kw)


def build_detail_skeletons(methods: list[str]) -> tuple[go.Figure, go.Figure, go.Figure]:
    """Three linked figures: full-length, zoom, and the UMAP panel row.

    Split rather than one tall subplot grid because the two time figures need
    different shared x-ranges, and because the brush handler is far easier to get
    right when each figure has exactly one time axis.
    """
    n_m = len(methods)

    # --- full length: lanes / raster / signal -----------------------------
    full = make_subplots(rows=3, cols=1, shared_xaxes=True,
                         row_heights=[0.10 * n_m + 0.10, 0.52, 0.28],
                         vertical_spacing=0.045,
                         subplot_titles=("classification lanes", "spike raster",
                                         "ranking signal"))
    for m in methods:
        full.add_trace(go.Scatter(x=[], y=[], fill="toself", mode="lines",
                                  line=dict(width=0),
                                  fillcolor=METHOD_COLORS.get(m, "#333"),
                                  name=m, hoverinfo="skip"), row=1, col=1)
    full.add_trace(go.Scatter(x=[], y=[], mode="markers", marker=dict(size=0.1),
                              showlegend=False, hoverinfo="skip"), row=2, col=1)
    full.add_trace(_empty_scatter("post_frac_gt_0_5", INK), row=3, col=1)
    full.add_trace(_empty_scatter("participation", "#4c72b0"), row=3, col=1)
    full.update_layout(
        template="plotly_white", height=190 + 26 * n_m + 380,
        margin=dict(l=120, r=24, t=56, b=44), dragmode="select",
        selectdirection="h", font=dict(color=INK),
        legend=dict(orientation="h", y=1.06, x=0, font=dict(size=10)),
    )
    full.update_yaxes(row=1, col=1, tickmode="array",
                      tickvals=[i + 0.5 for i in range(n_m)],
                      ticktext=methods[::-1], tickfont=dict(size=9),
                      range=[0, n_m], showgrid=False, zeroline=False)
    full.update_yaxes(row=2, col=1, showticklabels=False, showgrid=False,
                      zeroline=False, title_text="units")
    full.update_yaxes(row=3, col=1, title_text="value")
    full.update_xaxes(row=3, col=1, title_text="time (s)")

    # --- zoom: lanes / raster --------------------------------------------
    zoom = make_subplots(rows=2, cols=1, shared_xaxes=True,
                         row_heights=[0.10 * n_m + 0.10, 0.60],
                         vertical_spacing=0.05,
                         subplot_titles=("zoom — classification lanes",
                                         "zoom — spike raster"))
    for m in methods:
        zoom.add_trace(go.Scatter(x=[], y=[], fill="toself", mode="lines",
                                  line=dict(width=0),
                                  fillcolor=METHOD_COLORS.get(m, "#333"),
                                  name=m, showlegend=False,
                                  hoverinfo="skip"), row=1, col=1)
    zoom.add_trace(go.Scatter(x=[], y=[], mode="markers", marker=dict(size=0.1),
                              showlegend=False, hoverinfo="skip"), row=2, col=1)
    zoom.update_layout(template="plotly_white", height=150 + 26 * n_m + 340,
                       margin=dict(l=120, r=24, t=56, b=44), dragmode="select",
                       selectdirection="h", font=dict(color=INK))
    zoom.update_yaxes(row=1, col=1, tickmode="array",
                      tickvals=[i + 0.5 for i in range(n_m)],
                      ticktext=methods[::-1], tickfont=dict(size=9),
                      range=[0, n_m], showgrid=False, zeroline=False)
    zoom.update_yaxes(row=2, col=1, showticklabels=False, showgrid=False,
                      zeroline=False, title_text="units")
    zoom.update_xaxes(row=2, col=1, title_text="time (s)")

    # --- UMAP panels ------------------------------------------------------
    panels = methods + ["clusters", "local ID"]
    cols = 4
    rows = int(np.ceil(len(panels) / cols))
    umap = make_subplots(rows=rows, cols=cols, subplot_titles=panels,
                         horizontal_spacing=0.035, vertical_spacing=0.09)
    for i, _p in enumerate(panels):
        r, c = i // cols + 1, i % cols + 1
        umap.add_trace(go.Scattergl(x=[], y=[], mode="markers",
                                    marker=dict(size=2.4, color=UMAP_REST_GREY),
                                    showlegend=False,
                                    hovertemplate="t=%{customdata:.2f}s<extra></extra>"),
                       row=r, col=c)
        umap.add_trace(go.Scattergl(x=[], y=[], mode="markers",
                                    marker=dict(size=4.0, color=SELECT_COLOR,
                                                line=dict(width=0)),
                                    showlegend=False, hoverinfo="skip",
                                    name="brushed"), row=r, col=c)
    umap.update_layout(template="plotly_white", height=300 * rows + 70,
                       margin=dict(l=24, r=24, t=60, b=24), font=dict(color=INK),
                       dragmode="pan")
    umap.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
    umap.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)
    return full, zoom, umap


# ---------------------------------------------------------------------------
# Page assembly
# ---------------------------------------------------------------------------


_JS = r"""
<script>
(function () {
  const W = window.__WELLS__, METHODS = window.__METHODS__;
  const MC = window.__MCOLORS__, NM = METHODS.length;
  const full = document.getElementById('fig-full');
  const zoom = document.getElementById('fig-zoom');
  const umap = document.getElementById('fig-umap');
  const sel  = document.getElementById('well-select');
  let cur = 0, hiFull = false, hiZoom = false;

  // Spans -> one None-separated polygon per method. A single trace per lane
  // keeps the payload small; per-vertex customdata is deliberately omitted
  // (in the reference 100-panel page that block alone was ~4.4 MB).
  function lane(spans, laneIdx) {
    const xs = [], ys = [], y0 = NM - 1 - laneIdx + 0.12, y1 = y0 + 0.76;
    for (const [a, b] of spans) {
      xs.push(a, a, b, b, null);
      ys.push(y0, y1, y1, y0, null);
    }
    return {x: xs, y: ys};
  }

  function timeTraces(w, x0, x1) {
    const out = [];
    for (let i = 0; i < NM; i++) {
      const s = (w.spans[METHODS[i]] || []).filter(p => p[1] >= x0 && p[0] <= x1);
      out.push(lane(s, i));
    }
    return out;
  }

  function rasterImage(uri, rowRef) {
    // The image is anchored to the axis *domain* while the axis carries data
    // coordinates - that pairing is what makes the lanes and the brush line up
    // with the pixels underneath.
    return {source: uri, xref: rowRef.x + ' domain', yref: rowRef.y + ' domain',
            x: 0, y: 1, sizex: 1, sizey: 1, xanchor: 'left', yanchor: 'top',
            sizing: 'stretch', layer: 'below'};
  }

  function selectWell(i) {
    cur = i; hiFull = false; hiZoom = false;
    const w = W[i];
    document.getElementById('well-title').textContent = w.name + '   [' + w.category + ']';
    document.getElementById('well-sub').textContent = w.subtitle;

    // ---- full-length figure
    const lanes = timeTraces(w, 0, w.tmax);
    const upd = {x: [], y: []};
    for (const l of lanes) { upd.x.push(l.x); upd.y.push(l.y); }
    upd.x.push([0, w.tmax]); upd.y.push([0, w.n_units]);          // raster spacer
    upd.x.push(w.sig_t); upd.y.push(w.sig_rank);
    upd.x.push(w.sig_t); upd.y.push(w.sig_part);
    Plotly.restyle(full, upd, upd.x.map((_, k) => k));
    Plotly.relayout(full, {
      images: w.raster_lo ? [rasterImage(w.raster_lo, {x: 'x2', y: 'y2'})] : [],
      'xaxis.range': [0, w.tmax], 'xaxis2.range': [0, w.tmax],
      'xaxis3.range': [0, w.tmax],
      'yaxis2.range': [0, w.n_units], 'yaxis.range': [0, NM],
      shapes: [{type: 'rect', xref: 'x', yref: 'paper', x0: w.z0, x1: w.z1,
                y0: 0, y1: 1, fillcolor: '#f2c14e', opacity: 0.22,
                line: {width: 0}, layer: 'below'}]
    });

    // ---- zoom figure
    const zl = timeTraces(w, w.z0, w.z1);
    const zu = {x: [], y: []};
    for (const l of zl) { zu.x.push(l.x); zu.y.push(l.y); }
    zu.x.push([w.z0, w.z1]); zu.y.push([0, w.n_units]);
    Plotly.restyle(zoom, zu, zu.x.map((_, k) => k));
    Plotly.relayout(zoom, {
      images: w.raster_zoom_lo ? [rasterImage(w.raster_zoom_lo, {x: 'x2', y: 'y2'})] : [],
      'xaxis.range': [w.z0, w.z1], 'xaxis2.range': [w.z0, w.z1],
      'yaxis2.range': [0, w.n_units], 'yaxis.range': [0, NM]
    });

    // ---- UMAP panels: base trace per panel, plus an empty brush overlay
    const panels = METHODS.concat(['clusters', 'local ID']);
    const ux = [], uy = [], ucol = [], ucd = [], idx = [];
    for (let p = 0; p < panels.length; p++) {
      const name = panels[p];
      let colors;
      if (name === 'clusters') {
        colors = w.clusters.map(c => c < 0 ? '#e8e8e8' : PAL[c % PAL.length]);
      } else if (name === 'local ID') {
        const lo = Math.min(...w.idv), hi = Math.max(...w.idv);
        colors = w.idv.map(v => viridis((v - lo) / Math.max(hi - lo, 1e-9)));
      } else {
        const set = new Set(w.masks[name] || []);
        colors = w.ex.map((_, k) => set.has(k) ? MC[name] : '#c8ccd4');
      }
      ux.push(w.ex); uy.push(w.ey); ucol.push(colors); ucd.push(w.t);
      idx.push(p * 2);
      ux.push([]); uy.push([]); ucol.push(SELCOL); ucd.push([]);
      idx.push(p * 2 + 1);
    }
    Plotly.restyle(umap, {x: ux, y: uy, 'marker.color': ucol, customdata: ucd},
                   idx.map((_, k) => k));
    updateHiresButtons();
    clearBrush();
  }

  const PAL = ['#4c72b0','#dd8452','#55a868','#c44e52','#8172b3','#937860',
               '#da8bc3','#8c8c8c','#ccb974','#64b5cd','#1f77b4','#ff7f0e',
               '#2ca02c','#d62728','#9467bd','#8c564b','#e377c2','#7f7f7f',
               '#bcbd22','#17becf'];
  const SELCOL = '#111111';
  function viridis(u) {
    u = Math.max(0, Math.min(1, u));
    const s = [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]];
    const x = u * (s.length - 1), i = Math.min(Math.floor(x), s.length - 2), f = x - i;
    const c = s[i].map((v, k) => Math.round(v + f * (s[i + 1][k] - v)));
    return 'rgb(' + c.join(',') + ')';
  }

  // ---- brushing ---------------------------------------------------------
  function applyBrush(x0, x1) {
    const w = W[cur], t = w.t;
    const bx = [], by = [];
    for (let k = 0; k < t.length; k++) {
      if (t[k] >= x0 && t[k] <= x1) { bx.push(w.ex[k]); by.push(w.ey[k]); }
    }
    const panels = METHODS.length + 2, X = [], Y = [], I = [];
    for (let p = 0; p < panels; p++) { X.push(bx); Y.push(by); I.push(p * 2 + 1); }
    Plotly.restyle(umap, {x: X, y: Y}, I);
    document.getElementById('brush-label').textContent =
      bx.length ? ('brushed ' + x0.toFixed(2) + '–' + x1.toFixed(2) + ' s  ·  ' +
                   bx.length + ' bins highlighted') : 'no bins in range';
  }
  function clearBrush() {
    const panels = METHODS.length + 2, X = [], Y = [], I = [];
    for (let p = 0; p < panels; p++) { X.push([]); Y.push([]); I.push(p * 2 + 1); }
    Plotly.restyle(umap, {x: X, y: Y}, I);
    document.getElementById('brush-label').textContent =
      'drag on a time panel to highlight those bins in the UMAP';
  }

  // Relayout emits xaxis.range[0] / xaxis.range[1] as separate keys on zoom, and
  // an autorange flag on double-click reset. Box-select emits plotly_selected
  // with a range keyed to the originating subplot's axis. Handle all three.
  function wireBrush(div) {
    div.on('plotly_selected', ev => {
      if (!ev || !ev.range) return;
      const k = Object.keys(ev.range).find(kk => kk.startsWith('x'));
      if (k) applyBrush(ev.range[k][0], ev.range[k][1]);
    });
    div.on('plotly_relayout', ev => {
      if (!ev) return;
      if (ev['xaxis.autorange'] || ev['xaxis2.autorange']) { clearBrush(); return; }
      const lo = ev['xaxis.range[0]'] ?? ev['xaxis2.range[0]'] ?? ev['xaxis3.range[0]'];
      const hi = ev['xaxis.range[1]'] ?? ev['xaxis2.range[1]'] ?? ev['xaxis3.range[1]'];
      if (lo !== undefined && hi !== undefined) applyBrush(lo, hi);
    });
    div.on('plotly_deselect', clearBrush);
  }

  // ---- on-demand hi-res rasters ----------------------------------------
  function updateHiresButtons() {
    const w = W[cur];
    const bf = document.getElementById('hi-full'), bz = document.getElementById('hi-zoom');
    for (const [b, src, on] of [[bf, w.raster_hi, hiFull], [bz, w.raster_zoom_hi, hiZoom]]) {
      b.disabled = !src;
      b.textContent = !src ? 'hi-res unavailable'
                           : (on ? 'hi-res loaded ✓' : 'load 500 dpi raster');
    }
  }
  function loadHires(div, src, which) {
    if (!src) return;
    const probe = new Image();
    probe.onload = () => {
      Plotly.relayout(div, {'images[0].source': src});
      if (which === 'full') hiFull = true; else hiZoom = true;
      updateHiresButtons();
    };
    // file:// or a moved HTML without its rasters/ folder: say so rather than
    // silently leaving the low-res image in place.
    probe.onerror = () => {
      const b = document.getElementById(which === 'full' ? 'hi-full' : 'hi-zoom');
      b.textContent = 'hi-res unavailable (rasters/ not found)';
      b.disabled = true;
    };
    probe.src = src;
  }

  // ---- wiring -----------------------------------------------------------
  sel.addEventListener('change', () => selectWell(parseInt(sel.value, 10)));
  document.getElementById('prev').onclick = () => {
    sel.value = Math.max(0, cur - 1); selectWell(parseInt(sel.value, 10)); };
  document.getElementById('next').onclick = () => {
    sel.value = Math.min(W.length - 1, cur + 1); selectWell(parseInt(sel.value, 10)); };
  document.getElementById('hi-full').onclick = () => loadHires(full, W[cur].raster_hi, 'full');
  document.getElementById('hi-zoom').onclick = () => loadHires(zoom, W[cur].raster_zoom_hi, 'zoom');
  document.getElementById('clear-brush').onclick = clearBrush;

  const ov = document.getElementById('fig-overview');
  if (ov) ov.on('plotly_click', ev => {
    const y = ev.points[0].y, i = W.findIndex(w => w.name === y);
    if (i >= 0) { sel.value = i; selectWell(i);
                  document.getElementById('detail').scrollIntoView({behavior: 'smooth'}); }
  });

  wireBrush(full); wireBrush(zoom);
  selectWell(0);
})();
</script>
"""


_CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
       margin: 0 auto; max-width: 1680px; padding: 24px 28px 80px; color: #1A1712; }
h1 { font-size: 21px; margin: 0 0 4px; }
h2 { font-size: 16px; margin: 34px 0 8px; border-bottom: 1px solid #E4DFD4; padding-bottom: 5px; }
.sub { color: #8A8272; font-size: 13px; margin: 0 0 18px; }
.bar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap;
       background: #F7F5F1; border: 1px solid #E4DFD4; border-radius: 6px;
       padding: 10px 12px; margin: 10px 0 14px; position: sticky; top: 0; z-index: 20; }
select, button { font-size: 13px; padding: 5px 9px; border: 1px solid #CFC9BC;
                 border-radius: 4px; background: #fff; color: #1A1712; cursor: pointer; }
button:disabled { color: #A9A296; cursor: default; background: #F2F0EB; }
#well-title { font-weight: 600; font-size: 15px; }
#well-sub, #brush-label { color: #8A8272; font-size: 12px; }
table.cat { border-collapse: collapse; font-size: 12px; margin: 6px 0 4px; }
table.cat td { padding: 2px 12px 2px 0; vertical-align: top; }
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px;
          margin-right: 6px; }
.note { color: #8A8272; font-size: 12px; line-height: 1.5; }
code { background: #F2F0EB; padding: 1px 4px; border-radius: 3px; font-size: 12px; }
"""


def build_page(results, all_rows: list[dict], index_df, out_path: Path, *,
               hires: bool = True, min_duration_s: float = 0.09,
               seed: int = 42) -> Path:
    """Assemble the whole page and write it to ``out_path``."""
    import plotly.io as pio

    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    seen = {m.name for r in results for m in r.methods}
    methods = [m for m in ARM_ORDER if m in seen] + sorted(seen - set(ARM_ORDER))

    logger.info("building payload for %d wells (hires=%s)", len(results), hires)
    wells = []
    for i, res in enumerate(results, 1):
        wells.append(build_well_payload(res, out_dir, hires))
        if i % 10 == 0:
            logger.info("  payload %d/%d", i, len(results))

    headline = build_headline(all_rows, index_df, methods)
    overview = build_overview(all_rows, methods)
    full, zoom, umap = build_detail_skeletons(methods)

    cfg = {"displaylogo": False, "responsive": True}
    # plotly.js is embedded once, in the first figure only; the rest reference it.
    html_head = pio.to_html(headline, include_plotlyjs=True, full_html=False,
                            div_id="fig-headline", config=cfg)
    html_ov = pio.to_html(overview, include_plotlyjs=False, full_html=False,
                          div_id="fig-overview", config=cfg)
    html_full = pio.to_html(full, include_plotlyjs=False, full_html=False,
                            div_id="fig-full", config=cfg)
    html_zoom = pio.to_html(zoom, include_plotlyjs=False, full_html=False,
                            div_id="fig-zoom", config=cfg)
    html_umap = pio.to_html(umap, include_plotlyjs=False, full_html=False,
                            div_id="fig-umap", config=cfg)

    options = "\n".join(
        f'<option value="{i}">{w["category"]:<12} · {w["name"]}</option>'
        for i, w in enumerate(wells))

    try:
        from render_method_comparison import CATEGORY_DOC, CATEGORY_ORDER
        cat_rows = "".join(
            f'<tr><td><span class="swatch" style="background:{CATEGORY_COLORS.get(c,"#999")}"></span>'
            f'<b>{c}</b></td><td>{CATEGORY_DOC[c]}</td></tr>'
            for c in CATEGORY_ORDER)
    except Exception:  # noqa: BLE001
        cat_rows = ""

    n_cat = {}
    for w in wells:
        n_cat[w["category"]] = n_cat.get(w["category"], 0) + 1

    payload = json.dumps(wells, separators=(",", ":"))
    doc = f"""<!doctype html>
<html><head><meta charset="utf-8">
<title>Burst method comparison — {len(wells)} wells</title>
<style>{_CSS}</style></head><body>

<h1>Burst-classification method comparison</h1>
<p class="sub">{len(wells)} wells drawn from {len(index_df)} indexed ·
stratified by failure mode · seed {seed} ·
minimum event duration {int(round(min_duration_s * 1000))} ms ·
methods run in the 5-D embedding production clusters; the scatters below show a
2-D UMAP for display only.</p>

<table class="cat">{cat_rows}</table>
<p class="note">Sampled per category: {", ".join(f"{k} {v}" for k, v in sorted(n_cat.items()))}</p>

<h2>The question</h2>
{html_head}
<p class="note">
<b>Arms.</b> <code>shipped</code> is production unchanged (eps=0, magnitude
selection, <code>posterior_peak&nbsp;&ge;&nbsp;0.4</code>). <code>eps+ID</code> and
<code>eps+ID+dur</code> keep the hyperparameters believed stable across datasets
and add the rest-referenced local-ID gate. <code>unsupervised</code> uses no
hand-set constant at all: cluster selection, burst presence and minimum duration
all come from the well's own circular-shift surrogate null, and it is permitted to
answer "no bursts" — which <code>_select_burst_clusters</code> cannot, since it
always keeps the top-ranked cluster. <code>pre_gate</code> is the raw bin mask,
shown only because an earlier version of this comparison mistook it for shipped
output; it is not what the pipeline writes.
</p>

<h2>Overview</h2>
{html_ov}

<h2 id="detail">Per-well detail</h2>
<div class="bar">
  <button id="prev">◀</button>
  <select id="well-select">{options}</select>
  <button id="next">▶</button>
  <span id="well-title"></span>
  <span id="well-sub"></span>
</div>
<div class="bar">
  <span id="brush-label">drag on a time panel to highlight those bins in the UMAP</span>
  <button id="clear-brush">clear</button>
  <button id="hi-full">load 500 dpi raster</button>
  <button id="hi-zoom">load 500 dpi raster (zoom)</button>
</div>
{html_full}
{html_zoom}
{html_umap}

<h2>How to read this</h2>
<p class="note">
Each <b>lane</b> is one method's burst classification over time. Where lanes
disagree, the methods disagree — the raster underneath is the only non-circular
check on which one is right, since every summary metric here is derived from
<code>post_frac_gt_0_5</code>, the same signal the burst selector already ranks
on. <b>Drag horizontally</b> on either time figure to highlight those bins in
every UMAP panel; double-click to clear. The full-resolution raster is a
separate file loaded only when you ask for it, so the page stays openable.
</p>

<script>
window.__WELLS__ = {payload};
window.__METHODS__ = {json.dumps(methods)};
window.__MCOLORS__ = {json.dumps({m: METHOD_COLORS.get(m, "#333") for m in methods})};
</script>
{_JS}
</body></html>
"""
    out_path.write_text(doc, encoding="utf-8")
    logger.info("wrote %s (%.1f MB)", out_path, out_path.stat().st_size / 1e6)
    return out_path
