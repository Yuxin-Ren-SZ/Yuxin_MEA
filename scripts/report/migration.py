"""Quantitative migration of the resting-state centroid.

Figure 6b draws the resting centroid drifting across treatment days as arrows
between UMAP centroids, and throws the numbers away. It has to: every well gets
its *own* pooled UMAP fit (``fig_umap_migration._pool_well``), so arrow length
and angle live in an arbitrary per-well coordinate system, and UMAP distances
are not metric. Nothing can be pooled across wells or arms.

This module measures the same migration where it *is* measurable — the bin-level
feature space the detector itself clusters in. That space is linear, metric, and
its axes mean the same thing in every well, so a displacement can be given a
length and a direction that survive averaging.

The construction, in order:

``sd``
    Per-feature standard deviation of pre-treatment resting bins, pooled over
    the whole cohort. Cohort-level rather than per-well: a per-well scale would
    put every well in different units *before* the well -> chip average.
``b-hat``
    The **burstward axis** — the baseline resting -> bursting contrast, scaled by
    ``sd`` and normalised. Fitted on pre-treatment recordings only, so it is
    fixed before any treatment effect exists, and it means something a reader
    can hold onto: "toward the kind of activity that makes a burst".
``o-hat``
    The orthogonal display axis — the leading (uncentred) principal direction of
    the residuals ``v - <v,b-hat> b-hat``, fitted on **Control wells only** so
    the frame stays blind to the treated arms, and signed so that it points the
    way Control actually drifts.
``v(rec)``
    ``(rest_centroid(rec) - mu_well) / sd`` — the migration vector, in units of
    baseline-resting SD, where ``mu_well`` is that well's own pre-treatment mean.

``(b-hat, o-hat)`` is shared by every well, so ``atan2(<v,o-hat>, <v,b-hat>)``
is a genuine angle that can be averaged, and ``||v||`` a genuine length.

Inference rides on the two signed projections only. ``||v||`` and the angle are
deterministic functions of them (``||v||**2 = par**2 + orth**2``), so testing
all four would test the same two numbers twice over and inflate the BH family;
they are reported as descriptives with chip-level intervals and no p-value.

Two facts about the data constrain everything downstream and are surfaced by
:func:`coverage` rather than hidden:

* ``feature_matrix`` is absent whenever the detector bailed for want of units,
  and that loss is **arm-biased** (Control 89% of post-treatment recordings
  usable, IVH_Early 59%, IVH_Late 74%). Every result is therefore conditional on
  the well still having sortable units, which is itself a treatment outcome.
* Usable pre-treatment recordings per well differ by arm (Control up to 4, the
  IVH arms at most 2), so the anchor ``mu_well`` is estimated more precisely in
  Control. Unbiased for the signed projections; for the positive quantity
  ``||v||`` see :func:`noise_floor` and the ``anchor="last"`` variant.
"""
from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats as S
from .panel_data import FOCUS_ARMS, MAIN_ARMS

logger = logging.getLogger("report.migration")

#: ``FF0`` and ``FF1`` are bit-identical in every trace on disk — the multi-scale
#: Fano factor at x0.5 and x1 collapse to one column (a defect in
#: ``ml_burst_features``). Keeping both would silently double-weight that scale
#: in the norm and in every projection, so one copy is dropped here. This does
#: not fix the upstream feature builder, which is out of scope: correcting it
#: would invalidate every ``burst_labels`` currently on disk.
DROP_FEATURES = ("FF1",)

#: The BH-FDR family: the two signed projections, and nothing else.
MIGRATION_METRICS = ["rest_drift_burstward", "rest_drift_orth"]
#: Descriptive read-outs — functions of the family, never separately tested.
#: Only the length belongs here. The angle is deliberately absent: everything
#: reached through :data:`stats.DIFF_METRICS` is differenced and median-ed
#: linearly, and both operations are wrong on a wrapping quantity — a rotation
#: from -170 deg to 170 deg reads as +340, and the median of {179, -179} is 0
#: where the circular median is 180. The angle stays a :func:`drift_table`
#: column and is only ever computed from the two projections, which are linear.
MIGRATION_DERIVED = ["rest_drift_len"]
#: Present in :func:`drift_table` but never routed through the linear chain.
ANGLE_COLUMN = "rest_drift_angle"

#: A resting centroid is only meaningful with enough bins behind it. F6b's
#: ``>= 5`` gate is far too lax for a 25-D direction.
MIN_REST_BINS = 200
#: Below this the "resting" set is a sliver of a wall-to-wall bursting recording
#: and its centroid describes something else. Measured: one recording sits at
#: 0.009, the next lowest at 0.46, so the gate is uncontroversial.
MIN_REST_FRAC = 0.25
#: Same requirement for the burst side of the baseline contrast that fixes b-hat.
MIN_BURST_BINS = 200

#: How the resting set is defined. ``detector`` is the default and matches F6b.
REST_MODES = ("detector", "no_noise")

#: Scaling each feature by its own baseline scatter is what makes displacements
#: comparable, but four of the temporal-derivative features have a baseline
#: scatter one to three orders of magnitude below every other feature
#: (``dParticipation_long`` at 4e-05 against a 7e-02 median), so they dominate
#: any direction fitted in the scaled space. ``drop_low_variance=True`` removes
#: features whose baseline scatter falls this far below the median and is
#: reported as a sensitivity: the burstward projection keeps its sign and its
#: size under it (IVH_Late -1.24 -> -0.88), while the orthogonal projection,
#: never significant to begin with, swings by several SD (+1.31 -> +2.16).
LOW_VARIANCE_RATIO = 0.1

#: Bumped whenever the shape or meaning of a cached table changes. The panel
#: cache is keyed on the inputs, not on this module, so without it an edit here
#: is served the previous version's table and fails somewhere far away — as the
#: switch from recording labels to well-level arms did.
_CACHE_VERSION = 3


# --------------------------------------------------------------------------- #
# Per-recording centroids
# --------------------------------------------------------------------------- #
def _rest_mask(labels: np.ndarray, burst_labels, mode: str) -> tuple[np.ndarray, str]:
    """``(mask, mode_used)`` for the resting bins of one recording.

    ``detector`` — the complement of the burst clusters, which is what F6b uses.
    It includes HDBSCAN noise (``-1``).

    ``no_noise`` additionally drops noise. That is *not* the default: on the
    ``hdbscan_all_noise`` / ``fallback_threshold`` paths the labels are only
    ``{1, -1}``, so excluding ``-1`` would leave the resting set empty. When
    that happens the mode falls back to ``detector`` and says so, rather than
    dividing by zero.
    """
    labels = np.asarray(labels)
    bl = list(burst_labels or [])
    rest = ~np.isin(labels, bl) if bl else np.ones(labels.shape, dtype=bool)
    if mode == "no_noise":
        strict = rest & (labels >= 0)
        if strict.sum() == 0:
            return rest, "detector(fallback)"
        return strict, "no_noise"
    return rest, "detector"


def _centroid_row(analysis_root, row: dict, rest_mode: str) -> dict:
    """Resting and bursting centroids for one well-recording.

    Always returns a row. A recording that cannot contribute carries
    ``trace_ok=False`` and a ``drop_reason``: which recordings drop out, and in
    which arm, is a result of this analysis rather than housekeeping.
    """
    from . import load as L

    out = {k: row.get(k) for k in (
        "well_uid", "sample_id", "canonical_group", "arm", "tau", "DIV",
        "recording_key", "rec_name", "well_id")}
    out.update(trace_ok=False, drop_reason="", n_bins=0, bin_size=np.nan,
               n_rest=0, n_burst=0, rest_frac=np.nan, noise_frac=np.nan,
               n_clusters=0, cluster_decision="", rest_mode_used="")

    path = L.ml_trace_path(analysis_root, row)
    if not path.exists():
        out["drop_reason"] = "no_trace"
        return out
    try:
        trace = L.load_ml_trace(analysis_root, row)
    except Exception as exc:  # noqa: BLE001 — a bad pickle is a coverage fact
        out["drop_reason"] = f"unreadable:{type(exc).__name__}"
        return out

    X = getattr(trace, "feature_matrix", None)
    names = list(getattr(trace, "feature_names", []) or [])
    labels = getattr(trace, "hdbscan_labels", None)
    if X is None or labels is None or not names:
        # The detector bailed — almost always < 15 sortable units. Arm-biased.
        out["drop_reason"] = "no_feature_matrix"
        return out

    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    keep = [i for i, n in enumerate(names) if n not in DROP_FEATURES]
    kept_names = [names[i] for i in keep]
    X = X[:, keep]

    out.update(
        n_bins=int(X.shape[0]),
        bin_size=float(getattr(trace, "bin_size", np.nan) or np.nan),
        n_clusters=int(len({int(x) for x in labels if int(x) >= 0})),
        cluster_decision=str(getattr(trace, "cluster_decision", "") or ""),
        noise_frac=float(np.mean(labels == -1)),
    )

    rest, mode_used = _rest_mask(labels, getattr(trace, "burst_labels", None), rest_mode)
    burst = ~rest
    out["rest_mode_used"] = mode_used
    out["n_rest"] = int(rest.sum())
    out["n_burst"] = int(burst.sum())
    out["rest_frac"] = float(rest.mean()) if rest.size else np.nan

    if out["n_rest"] < MIN_REST_BINS:
        out["drop_reason"] = "few_rest_bins"
        return out
    if out["rest_frac"] < MIN_REST_FRAC:
        out["drop_reason"] = "low_rest_frac"
        return out

    for name, val in zip(kept_names, np.nanmean(X[rest], axis=0)):
        out[f"c_rest_{name}"] = float(val)
    if out["n_burst"] >= MIN_BURST_BINS:
        for name, val in zip(kept_names, np.nanmean(X[burst], axis=0)):
            out[f"c_burst_{name}"] = float(val)
    out["trace_ok"] = True
    return out


def _centroid_worker(args) -> dict:
    """Module-level so :class:`ProcessPoolExecutor` can pickle it."""
    analysis_root, row, rest_mode = args
    try:
        return _centroid_row(Path(analysis_root), row, rest_mode)
    except Exception as exc:  # noqa: BLE001 — one bad well must not kill the walk
        return {**{k: row.get(k) for k in (
            "well_uid", "sample_id", "canonical_group", "arm", "tau", "DIV",
            "recording_key", "rec_name", "well_id")},
            "trace_ok": False, "drop_reason": f"error:{type(exc).__name__}"}


def _well_arms(tidy: pd.DataFrame) -> pd.Series:
    """``{well_uid: arm}`` from the well's own identity.

    ``canonical_group`` is a property of the *recording*: before treatment every
    well is labelled ``Control``, so 12 IVH_Early and 12 IVH_Late baseline
    recordings — and every baseline recording of the H2O2 / NPH / AraC wells —
    carry that label. Selecting or grouping on it would drop the treated arms'
    baselines and quietly admit four other arms' wells into the cohort.
    :func:`stats.arm_of` resolves the arm from all of a well's recordings.
    """
    return tidy.groupby("well_uid").canonical_group.agg(S.arm_of)


def _build_centroids(ctx, arms, rest_mode, workers) -> pd.DataFrame:
    tidy = ctx.tidy.copy()
    tidy["arm"] = tidy.well_uid.map(_well_arms(tidy))
    tidy = tidy[tidy.arm.isin(list(arms))]
    rows = tidy.to_dict("records")
    logger.info("walking %d well-recordings for resting centroids", len(rows))
    payload = [(str(ctx.analysis_root), r, rest_mode) for r in rows]
    if workers and workers > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            recs = list(pool.map(_centroid_worker, payload, chunksize=8))
    else:
        recs = [_centroid_worker(p) for p in payload]
    out = pd.DataFrame(recs)
    ok = int(out.trace_ok.sum())
    logger.info("resting centroids: %d/%d usable", ok, len(out))
    return out


def rest_centroids(ctx, *, arms=tuple(MAIN_ARMS), rest_mode: str = "detector",
                   workers: int = 8) -> pd.DataFrame:
    """One row per well-recording: resting + bursting centroid, and why not.

    Cached through :meth:`PanelContext.dataset`, so the ~9 GB of pickles is
    walked once per cohort and every panel afterwards reads a table.
    """
    if rest_mode not in REST_MODES:
        raise ValueError(f"rest_mode must be one of {REST_MODES}, got {rest_mode!r}")
    # ``workers`` is deliberately absent from the key — it is a scheduling knob,
    # not an input to the result, and folding it in would recompute the whole
    # walk every time the pool size changed.
    key = f"ds|rest_centroids|v{_CACHE_VERSION}|{','.join(sorted(arms))}|{rest_mode}"
    return ctx.cache.get(
        key, lambda: _build_centroids(ctx, list(arms), rest_mode, int(workers)))


def feature_columns(cent: pd.DataFrame, kind: str = "rest") -> list[str]:
    """Feature names present as ``c_<kind>_*`` columns, in trace order."""
    pre = f"c_{kind}_"
    return [c[len(pre):] for c in cent.columns if c.startswith(pre)]


# --------------------------------------------------------------------------- #
# Reference frame
# --------------------------------------------------------------------------- #
@dataclass
class MigrationFrame:
    """The shared coordinate system every well's displacement is read in.

    Fitted on pre-treatment recordings (``sd``, ``burstward``) and on Control
    wells (``resid_axis``) only, so no part of the frame can be shaped by the
    treated arms it is later used to compare.
    """

    feature_names: list[str]
    sd: np.ndarray
    burstward: np.ndarray
    resid_axis: np.ndarray
    n_pre_recordings: int
    n_burst_recordings: int

    def project(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(along b-hat, along o-hat)`` for one or many scaled displacements."""
        v = np.atleast_2d(np.asarray(v, dtype=float))
        return v @ self.burstward, v @ self.resid_axis


def _matrix(df: pd.DataFrame, names: list[str], kind: str) -> np.ndarray:
    return df[[f"c_{kind}_{n}" for n in names]].to_numpy(float)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-12:
        raise ValueError("cannot normalise a zero-length axis")
    return v / n


def _build_frame(ctx, arms, rest_mode, workers, drop_low_variance) -> MigrationFrame:
    cent = rest_centroids(ctx, arms=tuple(arms), rest_mode=rest_mode, workers=workers)
    ok = cent[cent.trace_ok].copy()
    names = feature_columns(ok, "rest")
    if not names:
        raise RuntimeError("no resting centroids available — run the precompute first")

    pre = ok[ok.tau < 0]
    if pre.empty:
        raise RuntimeError("no usable pre-treatment recordings — cannot fix the frame")

    # ``sd`` from baseline resting centroids, pooled over the cohort. A feature
    # that never moves before treatment gets a floor rather than a division by
    # zero; it then contributes nothing to any projection, which is correct.
    sd = np.nanstd(_matrix(pre, names, "rest"), axis=0, ddof=1)
    sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0)

    if drop_low_variance:
        floor = LOW_VARIANCE_RATIO * float(np.median(sd))
        keep = [i for i, s in enumerate(sd) if s >= floor]
        dropped = [names[i] for i in range(len(names)) if i not in set(keep)]
        logger.info("dropping %d low-variance features: %s", len(dropped), dropped)
        names = [names[i] for i in keep]
        sd = sd[keep]

    # b-hat: the baseline resting -> bursting contrast. Only recordings that
    # cleared MIN_BURST_BINS carry a burst centroid.
    bcols = [f"c_burst_{n}" for n in names]
    has_burst = pre.dropna(subset=[c for c in bcols if c in pre.columns])
    if len(has_burst) < 2:
        raise RuntimeError(
            f"only {len(has_burst)} baseline recordings carry a burst centroid; "
            "cannot fix the burstward axis")
    contrast = (np.nanmean(_matrix(has_burst, names, "burst"), axis=0)
                - np.nanmean(_matrix(has_burst, names, "rest"), axis=0))
    burstward = _unit(contrast / sd)

    # o-hat: leading PC of the Control-only post-treatment residuals. Control
    # wells alone, so the display axis is blind to the treated arms.
    ctrl = ok[(ok.arm == "Control") & (ok.tau > 0)]
    resid_axis = _residual_axis(ok, ctrl, names, sd, burstward)
    return MigrationFrame(
        feature_names=names, sd=sd, burstward=burstward, resid_axis=resid_axis,
        n_pre_recordings=int(len(pre)), n_burst_recordings=int(len(has_burst)),
    )


def _residual_axis(ok: pd.DataFrame, ctrl: pd.DataFrame, names, sd, burstward
                   ) -> np.ndarray:
    """Leading PC of Control post-treatment displacement, orthogonal to b-hat.

    Falls back to an arbitrary orthogonal direction when Control carries too
    little post-treatment data to define one — the frame stays valid, only the
    second display axis loses its meaning.
    """
    anchors = _well_anchors(ok, names, sd)
    rows = []
    for _, r in ctrl.iterrows():
        mu = anchors.get(r.well_uid)
        if mu is None:
            continue
        rows.append((_matrix(r.to_frame().T, names, "rest")[0] / sd) - mu)
    if len(rows) < 3:
        logger.warning("only %d Control displacements — display axis is arbitrary",
                       len(rows))
        basis = np.eye(len(names))
        for e in basis:
            resid = e - float(e @ burstward) * burstward
            if np.linalg.norm(resid) > 1e-6:
                return _unit(resid)
        raise RuntimeError("cannot build an axis orthogonal to the burstward axis")
    V = np.vstack(rows)
    V = V - (V @ burstward)[:, None] * burstward[None, :]
    # Deliberately *not* mean-centred. Centring would give the axis of largest
    # variance *around* Control's average drift, throwing away the common
    # movement — which is the very thing this axis is supposed to name. On this
    # cohort the two differ substantially (|cos| = 0.66): the uncentred axis
    # tracks Control's mean drift direction at |cos| = 0.94, the centred one at
    # 0.38. Uncentred is what "the leading direction of Control's own
    # post-treatment movement" means.
    _, _, vt = np.linalg.svd(V, full_matrices=False)
    axis = vt[0] - float(vt[0] @ burstward) * burstward
    axis = _unit(axis)
    # SVD fixes the axis only up to sign; pin it so the drawn plane does not
    # flip between runs or cohorts.
    if float(V.mean(axis=0) @ axis) < 0:
        axis = -axis
    return axis


def _well_anchors(ok: pd.DataFrame, names, sd, anchor: str = "mean"
                  ) -> dict[str, np.ndarray]:
    """``{well_uid: mu}`` — each well's baseline resting centroid, scaled by sd.

    ``mean`` averages every usable pre-treatment recording. ``last`` uses only
    the one nearest treatment, which is identical in construction for every well
    and so removes the arm-dependent anchor precision (Control wells carry up to
    4 baseline recordings, the IVH arms at most 2) at the cost of a noisier
    reference. Both are reported.
    """
    out: dict[str, np.ndarray] = {}
    pre = ok[ok.tau < 0]
    for wuid, sub in pre.groupby("well_uid"):
        if anchor == "last":
            sub = sub.sort_values("tau").tail(1)
        out[wuid] = np.nanmean(_matrix(sub, names, "rest"), axis=0) / sd
    return out


def frame(ctx, *, arms=tuple(MAIN_ARMS), rest_mode: str = "detector",
          workers: int = 8, drop_low_variance: bool = False) -> MigrationFrame:
    """The cohort-shared ``(b-hat, o-hat)`` frame, cached."""
    key = (f"ds|migration_frame|v{_CACHE_VERSION}|{','.join(sorted(arms))}|{rest_mode}"
           f"|lowvar={int(drop_low_variance)}")
    return ctx.cache.get(
        key, lambda: _build_frame(ctx, list(arms), rest_mode, workers,
                                  drop_low_variance))


# --------------------------------------------------------------------------- #
# Drift table
# --------------------------------------------------------------------------- #
def _build_drift(ctx, arms, rest_mode, anchor, workers, drop_low_variance
                 ) -> pd.DataFrame:
    cent = rest_centroids(ctx, arms=tuple(arms), rest_mode=rest_mode, workers=workers)
    fr = frame(ctx, arms=tuple(arms), rest_mode=rest_mode, workers=workers,
               drop_low_variance=drop_low_variance)
    ok = cent[cent.trace_ok].copy()
    names = fr.feature_names
    anchors = _well_anchors(ok, names, fr.sd, anchor=anchor)
    n_pre = ok[ok.tau < 0].groupby("well_uid").size().to_dict()

    Z = _matrix(ok, names, "rest") / fr.sd
    mu = np.vstack([anchors.get(w, np.full(len(names), np.nan))
                    for w in ok.well_uid])
    V = Z - mu
    par, orth = fr.project(V)
    out = ok[["well_uid", "sample_id", "canonical_group", "arm", "tau", "DIV",
              "recording_key", "rec_name", "well_id", "n_rest", "rest_frac",
              "noise_frac", "n_bins", "bin_size"]].copy()
    out["rest_drift_burstward"] = par
    out["rest_drift_orth"] = orth
    out["rest_drift_len"] = np.linalg.norm(V, axis=1)
    out["rest_drift_angle"] = np.degrees(np.arctan2(orth, par))
    out["n_pre"] = out.well_uid.map(n_pre).fillna(0).astype(int)
    for i, n in enumerate(names):
        out[f"v_{n}"] = V[:, i]
    return out.dropna(subset=MIGRATION_METRICS).reset_index(drop=True)


def drift_table(ctx, *, arms=tuple(MAIN_ARMS), rest_mode: str = "detector",
                anchor: str = "mean", workers: int = 8,
                drop_low_variance: bool = False) -> pd.DataFrame:
    """Per well-recording migration vector, its projections, length and angle."""
    if anchor not in ("mean", "last"):
        raise ValueError(f"anchor must be 'mean' or 'last', got {anchor!r}")
    key = (f"ds|migration_drift|v{_CACHE_VERSION}|{','.join(sorted(arms))}|{rest_mode}|{anchor}"
           f"|lowvar={int(drop_low_variance)}")
    return ctx.cache.get(
        key, lambda: _build_drift(ctx, list(arms), rest_mode, anchor, workers,
                                  drop_low_variance))


def tidy_with_drift(ctx, *, arms=tuple(MAIN_ARMS), rest_mode: str = "detector",
                    anchor: str = "mean", workers: int = 8,
                    drop_low_variance: bool = False) -> pd.DataFrame:
    """``ctx.tidy`` with the four migration columns merged on.

    Merged as ordinary per-well-recording columns so the existing chip-level
    chain in :mod:`scripts.report.stats` applies unchanged. The merge is
    asserted rather than trusted: ``well_response_by_tau`` silently skips any
    metric missing from ``tidy.columns``, so a mis-keyed join would produce an
    empty DiD table with no error anywhere.
    """
    dr = drift_table(ctx, arms=arms, rest_mode=rest_mode, anchor=anchor,
                     workers=workers, drop_low_variance=drop_low_variance)
    keys = ["well_uid", "recording_key", "rec_name", "well_id"]
    cols = keys + MIGRATION_METRICS + MIGRATION_DERIVED + ["n_pre"]
    merged = ctx.tidy.merge(dr[cols], on=keys, how="left", validate="one_to_one")
    for m in MIGRATION_METRICS + MIGRATION_DERIVED:
        if merged[m].notna().sum() == 0:
            raise RuntimeError(f"migration column {m!r} merged to all-NaN")
    return merged


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def response(ctx, *, arms=tuple(MAIN_ARMS), adjust: bool = False, **kw
             ) -> pd.DataFrame:
    """Per well x metric x tau-bin response, via the standard chain.

    The inner pre/post subtraction in :func:`stats.well_response_by_tau` is not
    redundant with the anchoring done here: it removes each well's own baseline
    day-to-day wander, which is the real noise floor. For ``rest_drift_len`` it
    also subtracts that well's baseline displacement, which is exactly the
    anchor-noise correction the positive quantity needs — though only for the
    wells that have more than one usable baseline recording.

    ``adjust=True`` residualises each response on the same well and bin's change
    in ``n_curated``. That is a **sensitivity, not the headline**: IVH kills
    units, so unit count sits on the causal path between treatment and drift.
    Adjusting for it estimates a direct effect holding survival fixed, which is
    a different question and is biased under the selection already present.
    """
    tw = tidy_with_drift(ctx, arms=arms, **kw)
    metrics = MIGRATION_METRICS + MIGRATION_DERIVED + ["n_curated"]
    resp = S.well_response_by_tau(tw, metrics=metrics)
    resp = resp[resp.arm.isin(list(arms))].reset_index(drop=True)
    if adjust:
        resp = _adjust_for_units(resp)
    return resp[resp.metric != "n_curated"].reset_index(drop=True)


def _adjust_for_units(resp: pd.DataFrame) -> pd.DataFrame:
    """Residualise each metric's response on the same well-bin's Δlog2 n_curated."""
    units = (resp[resp.metric == "n_curated"]
             [["well_uid", "tauc", "response"]]
             .rename(columns={"response": "d_units"}))
    out = resp.merge(units, on=["well_uid", "tauc"], how="left")
    for m in MIGRATION_METRICS + MIGRATION_DERIVED:
        sel = (out.metric == m) & out.d_units.notna() & out.response.notna()
        if sel.sum() < 3:
            continue
        x = out.loc[sel, "d_units"].to_numpy(float)
        y = out.loc[sel, "response"].to_numpy(float)
        if np.std(x) < 1e-12:
            continue
        slope, intercept = np.polyfit(x, y, 1)
        out.loc[sel, "response"] = y - slope * (x - x.mean())
        out.loc[sel, "adj_slope"] = slope
    return out.drop(columns=["d_units"], errors="ignore")


def did(ctx, *, arms=tuple(MAIN_ARMS), adjust: bool = False, **kw) -> pd.DataFrame:
    """Chip-level DiD of the two-metric family at the migration endpoint.

    The endpoint is computed on *this* response table rather than borrowed from
    the other figures: post-treatment trace availability is arm-biased, so the
    latest bin every chip still reaches need not be the same one.
    """
    resp = response(ctx, arms=arms, adjust=adjust, **kw)
    fam = resp[resp.metric.isin(MIGRATION_METRICS)]
    focus = [a for a in arms if a != "Control"] or FOCUS_ARMS
    return S.did_at_endpoint(fam, focus_arms=focus)


def endpoint(ctx, *, arms=tuple(MAIN_ARMS), **kw) -> float:
    resp = response(ctx, arms=arms, **kw)
    fam = resp[resp.metric.isin(MIGRATION_METRICS)]
    return S.primary_endpoint(fam, [a for a in arms if a != "Control"])


def noise_floor(ctx, *, arms=tuple(MAIN_ARMS), **kw) -> pd.DataFrame:
    """Baseline-only displacement: how far the resting centroid moves untreated.

    For wells with more than one usable pre-treatment recording, the distance
    from each baseline recording to the well's own baseline mean. This is the
    reference band ``rest_drift_len`` has to clear before a post-treatment
    displacement means anything, and it is measured, not assumed.
    """
    dr = drift_table(ctx, arms=arms, **kw)
    pre = dr[(dr.tau < 0) & (dr.n_pre >= 2)]
    if pre.empty:
        return pd.DataFrame(columns=["arm", "n_wells", "median", "p90"])
    rows = []
    for arm, sub in pre.groupby("arm"):
        x = sub.rest_drift_len.to_numpy(float)
        rows.append(dict(arm=arm, n_wells=int(sub.well_uid.nunique()),
                         n_recordings=len(x),
                         median=float(np.median(x)),
                         p90=float(np.percentile(x, 90))))
    return pd.DataFrame(rows)


def coverage(ctx, *, arms=tuple(MAIN_ARMS), rest_mode: str = "detector",
             workers: int = 8) -> pd.DataFrame:
    """Per arm x tau-bin: how many recordings exist, and how many are usable.

    Availability is itself an outcome here — the detector needs sortable units
    and IVH removes them — so this table is a result of the analysis, not a QC
    report, and every migration panel is conditional on it.
    """
    cent = rest_centroids(ctx, arms=tuple(arms), rest_mode=rest_mode, workers=workers)
    c = cent.copy()
    c["phase"] = np.where(c.tau < 0, "pre", np.where(c.tau > 0, "post", "day0"))
    # ``_tau_bin`` hands back a categorical; baseline rows are folded into a
    # single synthetic bin at -1, which a categorical column will not accept.
    c["tauc"] = pd.to_numeric(S._tau_bin(c.tau), errors="coerce").astype(float)
    c.loc[c.phase == "pre", "tauc"] = -1.0
    rows = []
    for (arm, tc), sub in c.groupby(["arm", "tauc"], dropna=True):
        rows.append(dict(
            arm=arm, tauc=float(tc), n_recordings=len(sub),
            n_usable=int(sub.trace_ok.sum()),
            frac_usable=float(sub.trace_ok.mean()),
            n_wells=int(sub.loc[sub.trace_ok, "well_uid"].nunique()),
        ))
    return pd.DataFrame(rows).sort_values(["arm", "tauc"]).reset_index(drop=True)


def drop_reasons(ctx, **kw) -> pd.DataFrame:
    """Per arm x drop reason counts — why recordings left the cohort."""
    cent = rest_centroids(ctx, **kw)
    bad = cent[~cent.trace_ok]
    if bad.empty:
        return pd.DataFrame(columns=["arm", "drop_reason", "n"])
    return (bad.groupby(["arm", "drop_reason"]).size()
            .rename("n").reset_index())
