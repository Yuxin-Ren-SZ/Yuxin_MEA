#!/usr/bin/env python3
"""Render per-well figures comparing burst-classification methods, on a
stratified random sample of wells.

Read-only. Everything is reconstructed from the ``debug_trace.pkl`` files the
ML burst detector already wrote, so nothing in the pipeline or in any config is
touched and no production output is rewritten.

Why sample rather than render everything
----------------------------------------
There are ~1845 traces. Rendering all of them costs a UMAP refit per well
(10-16 s single-threaded, because a fixed ``random_state`` disables umap-learn's
parallelism) and produces more figures than anyone will look at. Instead:

  1. **Index** every trace using only what is already stored — cluster count,
     burst fraction, run-length statistics, noise fraction. Cheap: no UMAP, no
     clustering, just reading the labels the pipeline persisted.
  2. **Categorise** each well by the failure mode its existing result exhibits
     (see ``CATEGORY_RULES``). The categories are the ones the method pilot
     identified, so the sample is guaranteed to contain the cases where the
     methods actually differ, instead of 40 wells that all look the same.
  3. **Sample** at random within each category with a fixed seed, spreading the
     draw across sample/plate so one batch cannot dominate.
  4. **Render** the full method comparison only for the drawn wells.

Usage
-----
    # step 1 (once; ~minutes, cached to <out>/well_index.csv)
    python scripts/render_method_comparison.py --out DIR --index-only

    # step 2: sample + render
    python scripts/render_method_comparison.py --out DIR --per-category 4

    # re-draw a specific well regardless of sampling
    python scripts/render_method_comparison.py --out DIR --wells CX169.41.rec0002.well017
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import prototype_trajectory_methods as P  # noqa: E402
from yuxin_mea.analysis.burst_null import posterior_shift_null  # noqa: E402
from yuxin_mea.analysis.ml_burst_cluster import temporal_merge  # noqa: E402
from prototype_trajectory_methods import (  # noqa: E402
    Well,
    apply_min_duration,
    embed,
    identify_rest,
    load_well,
    local_id,
    run_hdbscan,
    score,
    select_burst_by_magnitude,
)

logger = logging.getLogger("method_compare")

DEFAULT_ML_ROOT = "/mnt/Vol20tb2/SadeghLab/yuxin/analysis/ml_burst_data_umap"

# Colour per method. Grey is always "not burst".
REST_COLOR = "#c8ccd4"
METHOD_COLORS = {
    "on_disk": "#7f8c9b",
    "baseline": "#4c72b0",
    "eps": "#dd8452",
    "eps+dur": "#55a868",
    "eps+ID+dur": "#c44e52",
    "flasc": "#8172b3",
    "eps+dur+vel": "#937860",
}


# ---------------------------------------------------------------------------
# Step 1 — index every trace from what is already on disk
# ---------------------------------------------------------------------------


def _runs_of(mask: np.ndarray) -> np.ndarray:
    d = np.diff(np.r_[0, mask.astype(int), 0])
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return e - s


def well_name(parts: tuple) -> str:
    """Stable short id: ``{sample}.{run}.{rec}.{well}``.

    One definition, used for the index column, for ``--wells`` matching and for
    the figure filename, so all three agree.
    """
    if len(parts) < 8:
        return "/".join(parts[-3:])
    return f"{parts[-8]}.{parts[-4]}.{parts[-3]}.{parts[-2]}"


def _index_pop_contrast(trace_dir: str, t, lab: np.ndarray, bl: list) -> float:
    """Population-firing contrast of the shipped bin mask, from raw spikes.

    Indexed because it is the only cheap descriptor that is independent of the
    HMM posterior — it is what identifies wells whose burst calls carry no real
    population elevation, and those wells are 3.8 % of the cohort, so a random
    stratified draw barely catches them.
    """
    try:
        sp = np.load(Path(trace_dir) / "debug_spike_times.npy", allow_pickle=True).item()
        m = np.isin(lab, bl)
        bins = np.asarray(t.bins, dtype=float)
        if not m.any() or not (~m).any() or bins.size < 2:
            return float("nan")
        pop, _ = np.histogram(
            np.concatenate([np.asarray(v, dtype=float) for v in sp.values()]), bins=bins)
        base = float(np.median(pop))
        mad = float(np.median(np.abs(pop - base))) or 1.0
        z = (pop - base) / mad
        return round(float(z[m].mean() - z[~m].mean()), 3)
    except Exception:  # noqa: BLE001
        return float("nan")


def index_one(trace_dir: str) -> Optional[dict]:
    """Descriptors for one well, using only persisted fields.

    Deliberately does NOT refit UMAP or re-cluster: the point of the index is to
    be cheap enough to run over every trace so the sampling is representative.
    """
    p = Path(trace_dir) / "debug_trace.pkl"
    try:
        with open(p, "rb") as fh:
            t = pickle.load(fh)
    except Exception as exc:  # noqa: BLE001 — a corrupt trace must not kill the sweep
        logger.debug("%s: unreadable (%s)", trace_dir, exc)
        return None
    if t.feature_matrix is None or t.hdbscan_labels is None:
        return None

    lab = np.asarray(t.hdbscan_labels, dtype=int)
    bl = [int(x) for x in (t.burst_labels or [])]
    mask = np.isin(lab, bl)
    runs = _runs_of(mask)
    X = np.asarray(t.feature_matrix, dtype=float)
    fn = list(t.feature_names)
    rv = X[:, fn.index("post_frac_gt_0_5")]

    # .../{sample}/{date}/{plate}/{scan}/{run}/{rec}/{well}/ml_burst_detection
    parts = Path(trace_dir).parts
    return {
        "trace_dir": str(trace_dir),
        "name": well_name(parts),
        "sample_id": parts[-8] if len(parts) >= 8 else "?",
        "date": parts[-7] if len(parts) >= 8 else "?",
        "plate": parts[-6] if len(parts) >= 8 else "?",
        "run_id": parts[-4] if len(parts) >= 8 else "?",
        "rec": parts[-3],
        "well": parts[-2],
        "n_bins": int(len(lab)),
        "bin_ms": round(float(t.bin_size) * 1000, 1),
        "n_units": int(len(t.unit_ids or [])),
        "n_clusters": int(len(set(lab[lab >= 0]))),
        "n_burst_clusters": len(bl),
        "burst_pct": round(100.0 * float(mask.mean()), 3),
        "noise_pct": round(100.0 * float((lab == -1).mean()), 3),
        "n_runs": int(runs.size),
        "med_run": int(np.median(runs)) if runs.size else 0,
        "max_run": int(runs.max()) if runs.size else 0,
        "rank_p95": round(float(np.percentile(rv, 95)), 4),
        "pop_contrast": _index_pop_contrast(trace_dir, t, lab, bl),
        "hi_frac": round(float((rv > 0.5).mean()), 4),
        "decision": str(t.cluster_decision or ""),
    }


def build_index(ml_root: Path, out: Path, workers: int) -> "Any":
    import pandas as pd

    dirs = sorted(str(d) for d in ml_root.glob("*/*/*/*/*/rec*/well*/ml_burst_detection"))
    logger.info("indexing %d trace dirs with %d workers", len(dirs), workers)
    rows: list[dict] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(index_one, d): d for d in dirs}
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result()
                if r:
                    rows.append(r)
                if i % 200 == 0:
                    logger.info("  %d/%d", i, len(dirs))
    else:
        for i, d in enumerate(dirs, 1):
            r = index_one(d)
            if r:
                rows.append(r)
            if i % 200 == 0:
                logger.info("  %d/%d", i, len(dirs))

    df = pd.DataFrame(rows).sort_values("trace_dir").reset_index(drop=True)
    df["category"] = [categorise(r) for _, r in df.iterrows()]
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "well_index.csv", index=False)
    logger.info("wrote %s (%d wells)", out / "well_index.csv", len(df))
    return df


# ---------------------------------------------------------------------------
# Step 2 — categorise + stratified sample
# ---------------------------------------------------------------------------

CATEGORY_RULES: list[tuple[str, Callable[[dict], bool], str]] = [
    ("no_contrast",
     lambda r: float(r.get("pop_contrast", float("nan"))) < 1.0,
     "The burst calls carry no real population-firing elevation (<1 MAD above "
     "baseline). Measured from raw spikes, so this is independent of the HMM "
     "posterior every other metric routes through. 3.8 % of the cohort, and the "
     "only place the arms meaningfully disagree."),
    ("silent",
     lambda r: r["burst_pct"] < 1.0 or r["n_clusters"] < 5 or r["n_units"] < 10,
     "Near-inactive. Any minimum-duration filter can empty these wells entirely, "
     "turning 'a few short events' into 'no bursts' — worth eyeballing."),
    ("over_detect",
     lambda r: r["burst_pct"] > 30.0,
     "A third or more of the recording labelled burst. The signature of the "
     "diffuse dwelling-manifold cluster being swept into the burst set."),
    ("flicker",
     lambda r: r["med_run"] <= 2 and r["n_runs"] > 150,
     "Hundreds of events with a median length of 1-2 bins. Burst-like magnitude, "
     "no temporal extent."),
    ("fragmented",
     lambda r: r["n_clusters"] >= 60,
     "The trajectory shattered into many small clusters; the burst set is a "
     "dozen-odd fragments rather than one object."),
    ("typical",
     lambda r: True,
     "No obvious pathology in the existing result — the control group."),
]
CATEGORY_ORDER = [c for c, _, _ in CATEGORY_RULES]
CATEGORY_DOC = {c: d for c, _, d in CATEGORY_RULES}


def categorise(row: dict) -> str:
    """First matching rule wins; rules are ordered most-severe first."""
    for name, pred, _ in CATEGORY_RULES:
        try:
            if pred(row):
                return name
        except Exception:  # noqa: BLE001
            continue
    return "typical"


def _category_seed(seed: int, category: str) -> int:
    """Deterministic per-category seed, stable across Python processes.

    ``hash()`` is salted per interpreter (PYTHONHASHSEED), so it cannot be used
    here — the draw has to reproduce across runs and machines.
    """
    h = hashlib.sha1(category.encode()).digest()
    return (int(seed) + int.from_bytes(h[:4], "big")) % (2**32)


def sample_wells(df, per_category: int, seed: int):
    """Stratified random draw, spread across plates within each category.

    Sorting by a per-plate occurrence counter before taking the head means the
    first pick from each category comes from a different plate wherever the
    category spans plates, so a single batch cannot supply the whole stratum.

    **Each category gets its own generator.** Drawing every category from one
    shared ``rng`` in ``CATEGORY_ORDER`` sequence makes the draw depend on how
    many wells the *preceding* categories had, so widening ``per_category``
    reshuffles every stratum after the first and an earlier, smaller sample is
    not a subset of a larger one. Per-category seeding makes the draw stable
    under widening: the first N of a category are the same N whatever N grows to,
    so results already published from a 4-per-category run stay inside a
    20-per-category run.
    """
    picks = []
    for cat in CATEGORY_ORDER:
        sub = df[df["category"] == cat]
        if sub.empty:
            logger.warning("category %r is empty", cat)
            continue
        rng = np.random.default_rng(_category_seed(seed, cat))
        sub = sub.iloc[rng.permutation(len(sub))].copy()
        sub["_plate_seen"] = sub.groupby(["sample_id", "plate"]).cumcount()
        sub = sub.sort_values("_plate_seen", kind="stable")
        if len(sub) < per_category:
            logger.warning("category %r has only %d wells (asked for %d)",
                           cat, len(sub), per_category)
        picks.append(sub.head(per_category).drop(columns="_plate_seen"))
    import pandas as pd
    out = pd.concat(picks).reset_index(drop=True) if picks else df.head(0)
    logger.info("sampled %d wells: %s", len(out),
                dict(out["category"].value_counts()) if len(out) else {})
    return out


# ---------------------------------------------------------------------------
# Step 3 — methods under comparison
# ---------------------------------------------------------------------------


def events_from_mask(mask, w, *, biological_isi_s, gate_threshold=0.4,
                     closing_bins=3, merge_mad_scale=0.75, merge_floor_frac=0.70):
    """Bin mask -> events, exactly as ``compute_ml_bursts`` does it.

    The detector does not turn a mask straight into events: it runs
    ``temporal_merge`` (morphological closing + valley-bridging) and then gates
    each event on ``posterior_peak = max(ranking_signal)`` within it. Skipping
    either step is why the previous harness reproduced ``network_bursts.pkl`` on
    only 2 of 100 wells. Uses the real ``temporal_merge`` rather than a
    reimplementation so the two cannot drift.

    ``gate_threshold=0`` disables the gate (the unsupervised arm).

    Returns ``(gated_mask, events)`` where ``events`` are the surviving spans.
    """
    if not mask.any():
        return mask.copy(), []
    cands, _closed, _thr = temporal_merge(
        mask, w.t_centers, w.bins, w.bin_size, w.rank_values,
        closing_bins=int(closing_bins), merge_mad_scale=float(merge_mad_scale),
        merge_floor_frac=float(merge_floor_frac),
        merge_gap_s=3.0 * float(biological_isi_s),
    )
    kept, out = [], np.zeros_like(mask)
    for c in cands:
        in_ev = (w.t_centers >= c["start"]) & (w.t_centers < c["end"])
        if not in_ev.any():
            continue
        if float(gate_threshold) > 0 and float(w.rank_values[in_ev].max()) < float(gate_threshold):
            continue
        kept.append(c)
        out |= in_ev
    return out, kept


@dataclass
class MethodOutput:
    name: str
    mask: np.ndarray
    labels: np.ndarray          # cluster labels in the space the method used
    n_clusters: int
    n_selected: int
    note: str = ""
    n_events_override: Optional[int] = None   # merged + gated event count

    def n_events(self) -> int:
        """Merged, gated events where available; else raw contiguous runs.

        The override matters: ``temporal_merge`` lets one event span a gap, so
        counting runs of the raw mask over-counts relative to what the pipeline
        actually writes to ``network_bursts.pkl``.
        """
        if self.n_events_override is not None:
            return int(self.n_events_override)
        return int(_runs_of(self.mask).size)


def _magnitude_mask(w: Well, E: np.ndarray, eps: float):
    labels, _ = run_hdbscan(E, cluster_selection_epsilon=float(eps))
    sel = select_burst_by_magnitude(labels, w.rank_values)
    return labels, sel


def compute_methods(w: Well, E5: np.ndarray, E5v: Optional[np.ndarray],
                    id_emb: np.ndarray, min_duration_s: float,
                    biological_isi_s: float = 0.05,
                    null: Optional[object] = None) -> list[MethodOutput]:
    """A 2x2: {with, without ID gate} x {manual, null-derived thresholds}.

    ``cluster_selection_epsilon = 0.25`` is held fixed in all four arms — it is
    the hyperparameter under the hypothesis that it is stable across datasets and
    cell lines, so it is a constant of the experiment, not a variable.

    The two factors being crossed are the ones that actually decide what counts
    as a burst:

    * **thresholds** — *manual* is today's pair (``burst_mad_scale = 3.0`` for
      cluster selection, ``posterior_peak >= 0.4`` for the event gate); *auto*
      replaces both with quantities from the well's own circular-shift surrogate
      null, and additionally allows the honest answer "no bursts here", which
      ``_select_burst_clusters`` cannot give because it always keeps the
      top-ranked cluster.
    * **ID gate** — the rest-referenced local intrinsic dimension filter. It has
      no magnitude constant of its own: the reference is the resting cluster's
      own local ID, so it re-calibrates per well.

    ``pre_gate`` and ``shipped`` are carried as references, not as arms.
    ``shipped`` is production (eps=0), which is what isolates eps's own
    contribution against the ``eps`` arm.
    """
    out: list[MethodOutput] = []
    GATE = 0.4          # posterior_peak event gate — the manual threshold
    EPS = 0.25          # held fixed across all four arms

    def _rest_id(lab):
        rest = identify_rest(lab, w.X, w.feature_names)
        if rest < 0:
            return float("nan")
        return float(np.median(id_emb[lab == rest]))

    def _id_gate_events(mask, lab):
        """Drop whole *excursions* that are not more filamentary than rest.

        Applied per event, not per bin. A bin-level gate keeps some clusters
        along a trajectory and drops others, which shatters one contiguous
        excursion into slivers: measured on CX169/000041, 859 bins in 111 runs
        (mean 7.7 bins) became 296 bins in 198 runs (mean 1.5), and a subsequent
        minimum-duration filter then removed *every* event — a false negative on
        a well with obvious bursts. The question the gate is really asking is
        whether an excursion is filamentary, which is a property of the
        excursion, so it is asked once per event.
        """
        id_rest = _rest_id(lab)
        if not np.isfinite(id_rest) or not mask.any():
            return mask.copy(), id_rest
        out_m = np.zeros_like(mask)
        d = np.diff(np.r_[0, mask.astype(int), 0])
        for a_, b_ in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if float(np.median(id_emb[a_:b_])) < id_rest:
                out_m[a_:b_] = True
        # Every excursion looked like the resting manifold: that is a real answer
        # (the ID gate exists to be able to say so), so do not force one through.
        return out_m, id_rest

    def _emit(name, mask, lab, n_clusters, n_sel, note, gate):
        m, ev = events_from_mask(mask, w, biological_isi_s=biological_isi_s,
                                 gate_threshold=gate)
        out.append(MethodOutput(name, m, lab, n_clusters, n_sel, note,
                                n_events_override=len(ev)))

    # --- references ---------------------------------------------------------
    lab0, _ = run_hdbscan(E5, cluster_selection_epsilon=0.0)
    sel0 = select_burst_by_magnitude(lab0, w.rank_values)
    nc0 = len(set(lab0[lab0 >= 0]))
    out.append(MethodOutput("pre_gate", np.isin(lab0, sel0), lab0, nc0, len(sel0),
                            "raw bin mask — NOT what the pipeline ships"))
    _emit("shipped", np.isin(lab0, sel0), lab0, nc0, len(sel0),
          f"eps=0 + magnitude + posterior_peak>={GATE} (production)", GATE)

    # --- the 2x2 ------------------------------------------------------------
    lab_e, _ = run_hdbscan(E5, cluster_selection_epsilon=EPS)
    nc_e = len(set(lab_e[lab_e >= 0]))
    sel_manual = select_burst_by_magnitude(lab_e, w.rank_values)

    # manual thresholds, no ID gate
    _emit("eps", np.isin(lab_e, sel_manual), lab_e, nc_e, len(sel_manual),
          f"eps={EPS} + mad_scale=3.0 + posterior_peak>={GATE}", GATE)

    # manual thresholds + ID gate (event-level)
    m_id, id_rest = _id_gate_events(np.isin(lab_e, sel_manual), lab_e)
    _emit("eps+ID", m_id, lab_e, nc_e, len(sel_manual),
          f"+ event-level ID gate (rest ID {id_rest:.2f})", GATE)

    # null-derived thresholds, with and without the ID gate
    if null is not None and not getattr(null, "degenerate", True):
        if not null.significant:
            # No sustained co-activation beyond chance: the arm is allowed to
            # return nothing, which is the whole point of removing the constant.
            note_u = f"null: no bursts (p={null.p_value:.3f})"
            for nm in ("eps+auto", "eps+ID+auto"):
                _emit(nm, np.zeros_like(lab_e, dtype=bool), lab_e, nc_e, 0,
                      note_u, 0.0)
        else:
            ids = sorted(set(int(c) for c in lab_e) - {-1})
            sel_auto = [c for c in ids
                        if float(w.rank_values[lab_e == c].mean()) > null.cluster_thr]
            if not sel_auto and ids:
                sel_auto = [max(ids, key=lambda c: float(w.rank_values[lab_e == c].mean()))]
            min_dur = null.min_run_bins * w.bin_size
            note = (f"null cluster_thr {null.cluster_thr:.3f}, "
                    f"min run {null.min_run_bins} bins, p={null.p_value:.3f}")

            _emit("eps+auto",
                  apply_min_duration(np.isin(lab_e, sel_auto), w.bin_size, min_dur),
                  lab_e, nc_e, len(sel_auto), note, 0.0)

            # Duration first, then the ID gate: the gate asks about excursions,
            # so it must see merged excursions rather than raw bins.
            m_auto = apply_min_duration(np.isin(lab_e, sel_auto), w.bin_size, min_dur)
            m_auto_id, id_rest_a = _id_gate_events(m_auto, lab_e)
            _emit("eps+ID+auto", m_auto_id, lab_e, nc_e, len(sel_auto),
                  note + f", rest ID {id_rest_a:.2f}", 0.0)

    # --- optional 2-pass UMAP with the velocity block -----------------------
    # Off unless --velocity. Measured as a wash: it tracks eps+ID+dur closely and
    # the speed columns correlate 0.72-0.81 with the ranking feature itself, so
    # the second pass largely re-weights an axis the embedding already has.
    if E5v is not None:
        lab_v, _ = run_hdbscan(E5v, cluster_selection_epsilon=EPS)
        sel_v = select_burst_by_magnitude(lab_v, w.rank_values)
        m_v, _ = _id_gate_events(np.isin(lab_v, sel_v), lab_v)
        _emit("eps+ID+vel", m_v, lab_v,
              len(set(lab_v[lab_v >= 0])), len(sel_v),
              "2-pass UMAP, velocity weight 0.25", GATE)

    try:
        r = P.m_flasc(w, E5)
        _emit("flasc", r.burst_mask, lab0, r.n_clusters, r.n_objects,
              "hdbscan.BranchDetector + gate", GATE)
    except Exception as exc:  # noqa: BLE001
        logger.debug("flasc failed on %s: %s", w.name, exc)

    return out


# ---------------------------------------------------------------------------
# Step 3b — the figure
# ---------------------------------------------------------------------------


def _mask_spans(mask: np.ndarray, t: np.ndarray) -> list[tuple[float, float]]:
    d = np.diff(np.r_[0, mask.astype(int), 0])
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(float(t[a]), float(t[min(b, len(t) - 1)])) for a, b in zip(s, e)]


def _busiest_window(mask_ref: np.ndarray, t: np.ndarray, width_s: float) -> tuple[float, float]:
    """Window containing the most burst-labelled bins, for the zoom panel."""
    if not mask_ref.any():
        return float(t[0]), float(min(t[0] + width_s, t[-1]))
    bs = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    k = max(1, int(width_s / max(bs, 1e-9)))
    c = np.convolve(mask_ref.astype(float), np.ones(k), mode="valid")
    i = int(c.argmax())
    return float(t[i]), float(t[min(i + k, len(t) - 1)])


def _draw_bands(ax, methods: list[MethodOutput], t: np.ndarray,
                x0: float, x1: float) -> None:
    """One horizontal lane per method, each lane a classification track.

    Bands get their own axes rather than being stacked on top of the raster:
    sharing the raster's y-space made the lane labels collide with each other
    and with the unit ticks as soon as a well had many methods or few units.
    """
    for j, m in enumerate(methods):
        c = METHOD_COLORS.get(m.name, "#333333")
        y = len(methods) - 1 - j
        ax.add_patch(plt.Rectangle((x0, y + 0.12), x1 - x0, 0.76,
                                   color="#f4f5f7", lw=0, zorder=0))
        for a, b in _mask_spans(m.mask, t):
            if b >= x0 and a <= x1:
                ax.add_patch(plt.Rectangle((max(a, x0), y + 0.12),
                                           max(min(b, x1) - max(a, x0), 1e-9), 0.76,
                                           color=c, lw=0, zorder=2))
    ax.set_xlim(x0, x1)
    ax.set_ylim(0, len(methods))
    ax.set_yticks([len(methods) - 1 - j + 0.5 for j in range(len(methods))])
    ax.set_yticklabels([m.name for m in methods], fontsize=8)
    for tick, m in zip(ax.get_yticklabels(), methods):
        tick.set_color(METHOD_COLORS.get(m.name, "#333333"))
    ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _draw_raster(ax, spike_times: Optional[dict], x0: float, x1: float,
                 ms: float, mew: float) -> int:
    if not spike_times:
        ax.text(0.5, 0.5, "no debug_spike_times.npy", ha="center",
                transform=ax.transAxes, fontsize=9, color="#888888")
        return 10
    units = sorted(spike_times)
    for i, u in enumerate(units):
        s = np.asarray(spike_times[u], dtype=float)
        s = s[(s >= x0) & (s <= x1)]
        if s.size:
            ax.plot(s, np.full(s.size, i), "|", color="#2b2b2b", ms=ms, mew=mew,
                    rasterized=True)
    ax.set_ylim(-1, len(units))
    ax.set_ylabel(f"unit ({len(units)})", fontsize=8)
    return len(units)


def render_well(w: Well, methods: list[MethodOutput], E2: np.ndarray,
                id_emb: np.ndarray, spike_times: Optional[dict],
                meta: dict, out_png: Path) -> None:
    t = w.t_centers
    n_m = len(methods)
    ref = next((m.mask for m in methods if m.name == "eps+dur"), methods[0].mask)
    z0, z1 = _busiest_window(ref, t, 20.0)

    n_scatter = n_m + 2                       # methods + cluster-id + local-ID panels
    sc_cols = min(4, n_scatter)
    sc_rows = int(np.ceil(n_scatter / sc_cols))
    band_h = 0.26 * n_m

    fig = plt.figure(figsize=(4.6 * sc_cols, 11.0 + 1.1 * n_m + 3.2 * sc_rows))
    gs = fig.add_gridspec(
        6 + sc_rows, sc_cols,
        height_ratios=[band_h, 2.4, 1.5, band_h, 2.0, 0.13 * n_m + 0.30] + [3.0] * sc_rows,
        hspace=0.34, wspace=0.28,
    )

    # ---- 1. classification lanes + full-length raster -----------------------
    ax = fig.add_subplot(gs[0, :])
    _draw_bands(ax, methods, t, float(t[0]), float(t[-1]))
    ax.axvspan(z0, z1, color="#f2c14e", alpha=0.30, lw=0, zorder=3)
    ax.set_title(
        f"{meta['name']}   [{meta['category']}]   "
        f"{meta['sample_id']}/{meta['date']}/{meta['plate']}/{meta['run_id']}   "
        f"{w.Z.shape[0]} bins @ {w.bin_size*1000:.0f} ms   {meta['n_units']} units\n"
        f"lanes = burst classification per method; amber = zoom window below",
        fontsize=11, loc="left")

    ax = fig.add_subplot(gs[1, :])
    _draw_raster(ax, spike_times, float(t[0]), float(t[-1]), 1.6, 0.35)
    ax.axvspan(z0, z1, color="#f2c14e", alpha=0.18, lw=0, zorder=0)
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("time (s)", fontsize=8)
    ax.tick_params(labelsize=7)

    # ---- 2. the signal the selector ranks on -------------------------------
    ax = fig.add_subplot(gs[2, :])
    ax.plot(t, w.rank_values, lw=0.55, color="#2b2b2b", label="post_frac_gt_0_5")
    if "participation" in w.feature_names:
        ax.plot(t, w.X[:, w.feature_names.index("participation")], lw=0.45,
                color="#4c72b0", alpha=0.65, label="participation")
    for a, b in _mask_spans(ref, t):
        ax.axvspan(a, b, color=METHOD_COLORS["eps+dur"], alpha=0.22, lw=0)
    ax.axhline(0.5, color="#c44e52", lw=0.6, ls=":")
    ax.set_xlim(t[0], t[-1])
    ax.set_ylabel("value", fontsize=8)
    ax.set_xlabel("time (s)", fontsize=8)
    ax.legend(fontsize=7, loc="upper right", ncol=2, framealpha=0.9)
    ax.text(0.002, 1.06, "ranking signal the burst selector keys on; shading = recommended method",
            transform=ax.transAxes, fontsize=9, va="bottom")

    # ---- 3. zoom ------------------------------------------------------------
    ax = fig.add_subplot(gs[3, :])
    _draw_bands(ax, methods, t, z0, z1)
    ax.text(0.002, 1.04, f"zoom {z0:.1f}–{z1:.1f} s (densest burst window)",
            transform=ax.transAxes, fontsize=9, va="bottom")

    ax = fig.add_subplot(gs[4, :])
    _draw_raster(ax, spike_times, z0, z1, 3.2, 0.6)
    ax.set_xlim(z0, z1)
    ax.set_xlabel("time (s)", fontsize=8)
    ax.tick_params(labelsize=7)

    # ---- 4. metrics strip ---------------------------------------------------
    ax = fig.add_subplot(gs[5, :]); ax.axis("off")
    hdr = f"{'method':<13}{'clu':>5}{'sel':>5}{'burst%':>8}{'events':>8}{'med_bins':>10}  note"
    lines = [hdr, "-" * 130]
    for m in methods:
        r = _runs_of(m.mask)
        lines.append(f"{m.name:<13}{m.n_clusters:>5}{m.n_selected:>5}"
                     f"{100*m.mask.mean():>8.2f}{r.size:>8}"
                     f"{int(np.median(r)) if r.size else 0:>10}  {m.note}")
    ax.text(0, 1.0, "\n".join(lines), family="monospace", fontsize=7.4, va="top")

    # ---- 5. embedding scatters ---------------------------------------------
    panels: list[tuple[str, Callable[[Any], None]]] = []
    for m in methods:
        def _mk(mm=m):
            def draw(a):
                a.scatter(E2[~mm.mask, 0], E2[~mm.mask, 1], s=1.4, c=REST_COLOR,
                          lw=0, rasterized=True)
                a.scatter(E2[mm.mask, 0], E2[mm.mask, 1], s=1.8,
                          c=METHOD_COLORS.get(mm.name, "#333333"), lw=0, rasterized=True)
                a.set_title(f"{mm.name} — {100*mm.mask.mean():.1f}% burst", fontsize=9)
            return draw
        panels.append((m.name, _mk()))

    def _clusters(a):
        lab = methods[1].labels if len(methods) > 1 else methods[0].labels
        ids = sorted(set(int(c) for c in lab) - {-1})
        cmap = plt.get_cmap("tab20")
        a.scatter(E2[lab < 0, 0], E2[lab < 0, 1], s=1.2, c="#e6e6e6", lw=0, rasterized=True)
        for k, c in enumerate(ids):
            sel = lab == c
            a.scatter(E2[sel, 0], E2[sel, 1], s=1.4, color=cmap(k % 20), lw=0, rasterized=True)
        a.set_title(f"HDBSCAN clusters (n={len(ids)}, grey = noise)", fontsize=9)
    panels.append(("clusters", _clusters))

    def _localid(a):
        sc = a.scatter(E2[:, 0], E2[:, 1], s=1.6, c=id_emb, cmap="viridis", lw=0,
                       rasterized=True)
        plt.colorbar(sc, ax=a, fraction=0.046, pad=0.02)
        a.set_title(f"local intrinsic dim (TwoNN, median {np.median(id_emb):.2f})", fontsize=9)
    panels.append(("localid", _localid))

    for i, (_, draw) in enumerate(panels):
        a = fig.add_subplot(gs[6 + i // sc_cols, i % sc_cols])
        draw(a)
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_alpha(0.25)

    fig.text(0.005, 0.004,
             "Embedding shown is a 2-D UMAP for display only; every method was run in "
             "the 5-D embedding production clusters. Seed 42 throughout.",
             fontsize=7.5, color="#666666")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=115, bbox_inches="tight")
    plt.close(fig)


def render_overview(rows: list[dict], index_df, out_png: Path) -> None:
    """Cohort-level view: what the categories are, and how the methods differ."""
    import pandas as pd
    df = pd.DataFrame(rows)
    if df.empty:
        return
    methods = [m for m in METHOD_COLORS if m in set(df["method"])]

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))

    ax = axes[0]
    counts = index_df["category"].value_counts().reindex(CATEGORY_ORDER).fillna(0)
    ax.barh(list(counts.index), list(counts.values), color="#4c72b0")
    for i, v in enumerate(counts.values):
        ax.text(v, i, f" {int(v)}", va="center", fontsize=9)
    ax.set_title(f"WHOLE COHORT by category (n={len(index_df)})\n"
                 "— the sampling frame, not the sample", fontsize=9)
    ax.set_xlabel("wells")

    ax = axes[1]
    for i, m in enumerate(methods):
        v = df[df["method"] == m]["burst_pct"].values
        ax.scatter(np.full(v.size, i) + np.random.default_rng(0).normal(0, 0.06, v.size),
                   v, s=14, color=METHOD_COLORS[m], alpha=0.75, lw=0)
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color="#222", lw=1.6)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("% of bins labelled burst")
    ax.set_title(f"burst fraction per method — SAMPLED wells only "
                 f"(n={df.well.nunique()})", fontsize=9)

    ax = axes[2]
    for i, m in enumerate(methods):
        v = df[df["method"] == m]["med_run"].values
        ax.scatter(np.full(v.size, i) + np.random.default_rng(1).normal(0, 0.06, v.size),
                   v, s=14, color=METHOD_COLORS[m], alpha=0.75, lw=0)
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color="#222", lw=1.6)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("median event length (bins)")
    ax.set_yscale("symlog")
    ax.set_title(f"temporal coherence — SAMPLED wells only (n={df.well.nunique()})\n"
                 "higher = fewer 1-bin flickers", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def population_z(w: Well, spike_times: Optional[dict]) -> Optional[np.ndarray]:
    """Per-bin population firing, as a robust z against the well's own baseline.

    Computed from **raw spike times**, so it is independent of the HMM posterior
    and of every quantity the burst selector ranks on. This is the only judge in
    the comparison that is not partly self-fulfilling.
    """
    if not spike_times or w.bins.size < 2:
        return None
    allspk = np.concatenate([np.asarray(v, dtype=float) for v in spike_times.values()])
    pop, _ = np.histogram(allspk, bins=w.bins)
    base = float(np.median(pop))
    mad = float(np.median(np.abs(pop - base))) or 1.0
    return (pop - base) / mad


def judge(mask: np.ndarray, popz: Optional[np.ndarray], hot_z: float = 5.0) -> dict:
    """Contrast AND coverage. Neither means anything alone.

    ``contrast`` (mean population z inside the burst mask minus outside) rewards
    conservatism: label the single hottest bin and it scores high by
    construction. ``coverage`` (fraction of the well's genuinely hot bins that
    the mask captures) is the necessary counterweight — a method that finds one
    real burst and misses nineteen scores high contrast and low coverage.
    """
    if popz is None or mask.size != popz.size:
        return {"pop_contrast": float("nan"), "hot_coverage": float("nan"),
                "n_hot": 0}
    hot = popz > float(hot_z)
    if not mask.any() or not (~mask).any():
        # An empty mask is the correct answer on a silent well, so contrast is 0
        # (no claim made). Coverage is honestly 0 when there were hot bins to
        # find, and undefined when there were none.
        return {"pop_contrast": 0.0,
                "hot_coverage": 0.0 if hot.any() else float("nan"),
                "hot_purity": float("nan"), "n_hot": int(hot.sum())}
    return {
        "pop_contrast": round(float(popz[mask].mean() - popz[~mask].mean()), 3),
        # COVERAGE is recall over hot bins -- P(in mask | hot). This is the
        # counterweight to contrast. An earlier version computed P(hot | in mask)
        # and called it coverage; that is *precision*, which moves the same way as
        # contrast and so rewarded exactly the one-hot-bin conservatism the pair
        # was introduced to catch.
        "hot_coverage": round(float(mask[hot].mean()), 3) if hot.any() else float("nan"),
        # Purity kept alongside, named for what it is.
        "hot_purity": round(float(hot[mask].mean()), 3) if hot.any() else float("nan"),
        "n_hot": int(hot.sum()),
    }


@dataclass
class WellResult:
    """Everything both renderers need, computed once.

    All per-bin arrays are full length and aligned to ``well.t_centers``. Any
    subsampling for display happens in the presentation layer, never here: the
    local-ID estimate in particular is sensitive to the ratio of noise scale to
    kNN radius, so thinning the bins before estimating it would change the
    numbers rather than just the picture.
    """

    name: str
    meta: dict
    well: Well
    methods: list[MethodOutput]
    E2: np.ndarray                 # 2-D display embedding, full length
    id_emb: np.ndarray             # local intrinsic dimension, full length
    spike_times: Optional[dict]
    zoom: tuple[float, float]
    popz: Optional[np.ndarray] = None
    null: Optional[object] = None

    @property
    def rows(self) -> list[dict]:
        """One scorecard row per method — the table both outputs agree with."""
        out = []
        hi_frac = float((self.well.rank_values > 0.5).mean())
        for m in self.methods:
            r = _runs_of(m.mask)
            row = {
                "well": self.name, "category": self.meta["category"], "method": m.name,
                "n_clusters": m.n_clusters, "n_selected": m.n_selected,
                "burst_pct": round(100.0 * float(m.mask.mean()), 3),
                "n_events": m.n_events(),
                "med_run": int(np.median(r)) if r.size else 0,
                "note": m.note,
            }
            row.update(judge(m.mask, self.popz))
            # Circular by construction, and undefined where no bin exceeds 0.5 —
            # emitted only where it means something, and named so.
            row["recall_hi_circular"] = (
                score(self.well, P.MethodResult(m.name, m.mask, 0, 0, 0.0))["recall_hi"]
                if hi_frac > 0 else float("nan"))
            out.append(row)
        return out


def compute_well(row: dict, out: Path, min_duration_s: float,
                 with_velocity: bool) -> Optional[WellResult]:
    """Run every method on one well. Shared by the PNG and HTML renderers."""
    name = well_name(Path(row["trace_dir"]).parts)
    w = load_well(name, row["trace_dir"])
    if w is None:
        return None

    cache = out / "emb"
    E5 = embed(w.Z, cache, f"{name}.pass1")
    E2 = embed(w.Z, cache, f"{name}.display2d", n_components=2, min_dist=0.05)
    id_emb = local_id(E5, n_neighbors=50, estimator="TwoNN")

    E5v = None
    if with_velocity:
        from yuxin_mea.analysis.ml_burst_velocity import (
            build_velocity_features, scale_velocity_block,
        )
        V, _ = build_velocity_features(w.Z)
        E5v = embed(np.hstack([w.Z, scale_velocity_block(V, w.Z.shape[1], 0.25)]),
                    cache, f"{name}.pass2.w0.25")

    spikes = None
    sp = Path(row["trace_dir"]) / "debug_spike_times.npy"
    if sp.exists():
        try:
            spikes = np.load(sp, allow_pickle=True).item()
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s: spike times unreadable (%s)", name, exc)

    # biological_isi_s drives temporal_merge's gap; read the value the detector
    # actually used rather than recomputing it, so `shipped` reproduces exactly.
    bio_isi = 0.05
    diag = Path(row["trace_dir"]) / "diagnostics.json"
    if diag.exists():
        try:
            import json
            bio_isi = float(json.loads(diag.read_text()).get("biological_isi_s", bio_isi))
        except Exception:  # noqa: BLE001
            pass

    null = None
    if w.posteriors is not None:
        null = posterior_shift_null(w.posteriors, n_shuffle=200, random_state=42)

    methods = compute_methods(w, E5, E5v, id_emb, min_duration_s,
                              biological_isi_s=bio_isi, null=null)

    ref = next((m.mask for m in methods if m.name == "eps+dur"), methods[0].mask)
    zoom = _busiest_window(ref, w.t_centers, 20.0)

    return WellResult(name=name, meta={**row, "name": name}, well=w, methods=methods,
                      E2=E2, id_emb=id_emb, spike_times=spikes, zoom=zoom,
                      popz=population_z(w, spikes), null=null)


def process(row: dict, out: Path, min_duration_s: float, with_velocity: bool,
            want_png: bool = True) -> tuple[list[dict], Optional[WellResult]]:
    res = compute_well(row, out, min_duration_s, with_velocity)
    if res is None:
        return [], None
    if want_png:
        # The threshold is in the directory name: re-running at 60 or 150 ms must
        # not silently overwrite the 90 ms figures at the same path.
        fig_dir = out / f"figures_dur{int(round(min_duration_s * 1000))}ms"
        render_well(res.well, res.methods, res.E2, res.id_emb, res.spike_times,
                    res.meta, fig_dir / row["category"] / f"{res.name}.png")
    return res.rows, res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ml-root", type=Path, default=Path(DEFAULT_ML_ROOT))
    p.add_argument("--index-only", action="store_true")
    p.add_argument("--reindex", action="store_true", help="rebuild well_index.csv")
    p.add_argument("--per-category", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-duration-s", type=float, default=0.09)
    p.add_argument("--velocity", action="store_true",
                   help="also build the 2-pass UMAP velocity arm. Off by default: "
                        "it costs an extra UMAP fit per well (~19 min per 157 "
                        "wells) and measured as a wash against eps+ID+dur.")
    p.add_argument("--no-velocity", action="store_true",
                   help=argparse.SUPPRESS)   # accepted for back-compat; now the default
    p.add_argument("--wells", nargs="*", default=None,
                   help="render wells whose name or trace path contains any of "
                        "these substrings, ignoring sampling "
                        "(e.g. CX169.41.rec0002.well017)")
    p.add_argument("--limit", type=int, default=0,
                   help="cap how many wells are rendered (0 = no cap). Guards "
                        "against a broad --wells substring matching hundreds of "
                        "wells at ~40 s each.")
    p.add_argument("--workers", type=int, default=8, help="indexing workers")
    p.add_argument("--all-no-contrast", action="store_true",
                   help="add every well whose burst calls show no population-firing "
                        "elevation (pop_contrast < 1) on top of the stratified draw")
    p.add_argument("--html", action="store_true",
                   help="also emit the combined interactive Plotly page")
    p.add_argument("--no-png", action="store_true",
                   help="skip the per-well matplotlib figures (HTML only)")
    p.add_argument("--no-hires-rasters", action="store_true",
                   help="skip the 500-dpi sibling PNGs the HTML loads on demand "
                        "(~2-5 MB per well)")
    p.add_argument("--log-level", default="INFO")
    a = p.parse_args(argv)

    logging.basicConfig(level=a.log_level, format="%(asctime)s %(levelname)s %(message)s")
    a.out.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    idx_path = a.out / "well_index.csv"
    if a.reindex or not idx_path.exists():
        index_df = build_index(a.ml_root, a.out, a.workers)
    else:
        index_df = pd.read_csv(idx_path)
        logger.info("loaded %s (%d wells)", idx_path, len(index_df))
    if a.index_only:
        print(index_df["category"].value_counts().to_string())
        return 0

    if a.wells:
        mask = np.zeros(len(index_df), dtype=bool)
        for pat in a.wells:
            mask |= index_df["trace_dir"].str.contains(pat, regex=False).values
            mask |= index_df["name"].astype(str).str.contains(pat, regex=False).values
        picked = index_df[mask]
        logger.info("--wells matched %d wells", len(picked))
    else:
        picked = sample_wells(index_df, a.per_category, a.seed)
        if a.all_no_contrast and "pop_contrast" in index_df.columns:
            # Take EVERY no-contrast well, not a sample: they are the cases the
            # arms disagree on, and at 3.8 % of the cohort a stratified draw
            # catches only a handful.
            extra = index_df[index_df["pop_contrast"] < 1.0]
            before = len(picked)
            picked = (pd.concat([picked, extra])
                        .drop_duplicates(subset="trace_dir").reset_index(drop=True))
            logger.info("added all %d no-contrast wells (%d new after dedup)",
                        len(extra), len(picked) - before)
    if a.limit and len(picked) > a.limit:
        logger.warning("%d wells matched; rendering the first %d (--limit)",
                       len(picked), a.limit)
        picked = picked.head(a.limit)
    if picked.empty:
        logger.error("nothing to render")
        return 1

    print("\ncategory definitions")
    for c in CATEGORY_ORDER:
        print(f"  {c:<12} {CATEGORY_DOC[c]}")
    print()

    all_rows: list[dict] = []
    results: list[WellResult] = []
    for i, (_, row) in enumerate(picked.iterrows(), 1):
        logger.info("[%d/%d] %s (%s)", i, len(picked), row["trace_dir"], row["category"])
        try:
            rows, res = process(dict(row), a.out, a.min_duration_s,
                                a.velocity, want_png=not a.no_png)
            all_rows += rows
            if res is not None and a.html:
                results.append(res)
        except Exception as exc:  # noqa: BLE001 — one bad well must not stop the sweep
            logger.exception("failed on %s: %s", row["trace_dir"], exc)

    if all_rows:
        df = pd.DataFrame(all_rows)
        df.to_csv(a.out / f"method_comparison_dur{int(round(a.min_duration_s*1000))}ms.csv",
              index=False)
        fig_dir = a.out / f"figures_dur{int(round(a.min_duration_s * 1000))}ms"
        if not a.no_png:
            render_overview(all_rows, index_df, fig_dir / "_overview.png")
        num = ["burst_pct", "n_events", "med_run", "pop_contrast", "hot_coverage",
               "hot_purity", "n_clusters", "n_selected"]
        ARM_ORDER = ["pre_gate", "shipped", "eps", "eps+ID", "eps+auto",
                     "eps+ID+auto", "eps+ID+vel", "flasc"]
        order = [m for m in ARM_ORDER if m in set(df.method)]
        print("\n=== median across sampled wells ===")
        print(df.groupby("method")[num].median().reindex(order).round(3).to_string())
        if not a.no_png:
            print(f"\nfigures: {fig_dir}")
        print(f"table:   {a.out}/method_comparison_dur"
              f"{int(round(a.min_duration_s*1000))}ms.csv")

    if a.html and results:
        from method_comparison_html import build_page
        html_path = a.out / f"method_comparison_dur{int(round(a.min_duration_s*1000))}ms.html"
        build_page(results, all_rows, index_df, html_path,
                   hires=not a.no_hires_rasters,
                   min_duration_s=a.min_duration_s, seed=a.seed)
        size_mb = html_path.stat().st_size / 1e6
        print(f"page:    {html_path}  ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
