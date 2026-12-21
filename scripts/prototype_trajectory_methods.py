#!/usr/bin/env python3
"""Read-only pilot: compare methods for separating the burst *trajectory* from
the resting cluster in the ML burst detector's state space.

Nothing here touches production data or config. Every well is reconstructed from
an existing ``debug_trace.pkl`` (``feature_matrix`` + ``scaler_mean``/``std``),
so the z-normed space is byte-identical to what the detector clustered. UMAP is
refit and cached under ``--out``.

The problem
-----------
HDBSCAN on the 5-D UMAP embedding shatters the burst state: median 67 clusters
per well on CX169/000041, of which 12 are tagged burst by the magnitude
heuristic in ``_select_burst_clusters``. The burst is a low-density *filament*
(onset -> peak -> decay), not a blob, so a density clusterer cuts it into beads.

Methods compared (all scored on one scorecard)
----------------------------------------------
``baseline``
    Today's pipeline: HDBSCAN -> ``_select_burst_clusters`` magnitude threshold.
``stitch``
    Cluster-adjacency stitching. Build a graph over HDBSCAN cluster ids where an
    edge means "bins of A frequently follow/precede bins of B in time AND the
    clusters are adjacent in the embedding"; take connected components. Fixes the
    fact that clustering is time-blind and ``temporal_merge`` only patches it
    afterwards.
``flasc``
    ``hdbscan.BranchDetector``. Fit HDBSCAN with ``allow_single_cluster`` so the
    manifold is one object, then detect branches. Also yields ``centralities_``,
    which is 1/eccentricity -- low centrality == far from the resting core.
``localid``
    Per-bin local intrinsic dimension (``skdim`` lPCA / TwoNN), computed in both
    the 25-D z-normed space and the 5-D embedding. A filament is locally ~1-D
    where the dwelling manifold is ~2-3-D.
``ridge``
    Per-cluster elongation: PCA anisotropy and geodesic-path-length / Euclidean
    extent. Filaments score high on both.

Usage
-----
    python scripts/prototype_trajectory_methods.py --out /tmp/traj_pilot
    python scripts/prototype_trajectory_methods.py --out DIR --wells cx169
    python scripts/prototype_trajectory_methods.py --out DIR --velocity-sweep
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yuxin_mea.analysis.burst_common import _mask_to_candidates  # noqa: E402
from yuxin_mea.analysis.ml_burst_cluster import _select_burst_clusters  # noqa: E402
from yuxin_mea.analysis.ml_burst_velocity import (  # noqa: E402
    build_velocity_features,
    correlation_with_existing,
    scale_velocity_block,
)

logger = logging.getLogger("traj_pilot")

# Production clustering parameters (pipeline_config_local.json -> ml_burst_detection).
UMAP_KW = dict(n_components=5, n_neighbors=30, min_dist=0.0, metric="euclidean",
               random_state=42)
HDBSCAN_KW = dict(min_cluster_size=30, min_samples=5, cluster_selection_epsilon=0.0,
                  cluster_selection_method="eom", metric="euclidean")
RANKING_FEATURE = "post_frac_gt_0_5"
BURST_MAD_SCALE = 3.0

# Hand-adjudicated cluster ids from scripts/prototype_trajectory_burst.py. These
# are ids under the *on-disk* HDBSCAN run, so they are converted to a bin-level
# boolean mask before use -- methods that re-partition the space have no
# meaningful cluster-id correspondence, and cluster-level agreement would be
# undefined for three of the five methods.
CX138 = ("/mnt/benshalom-nas/analysis/Sadegh/new/CX138/ml_burst_data_umap/"
         "CX138/260325/T003346/Network/000012")
CX169 = ("/mnt/Vol20tb2/SadeghLab/yuxin/analysis/ml_burst_data_umap/"
         "CX169/260623/T003346/Network/000041")
HAND_LABELS = {
    "CX138.A2.well001": (f"{CX138}/rec0000/well001/ml_burst_detection", {0, 4, 5}, {2, 3}),
    "CX138.D5.well022": (f"{CX138}/rec0003/well022/ml_burst_detection", {1, 5, 6, 7, 8, 13, 15}, {22}),
}


# ---------------------------------------------------------------------------
# Well bundle
# ---------------------------------------------------------------------------


@dataclass
class Well:
    name: str
    X: np.ndarray                    # raw feature matrix (n_bins, n_feat)
    feature_names: list[str]
    Z: np.ndarray                    # background-z-normed -- the clustering space
    t_centers: np.ndarray
    bins: np.ndarray
    bin_size: float
    disk_labels: np.ndarray          # HDBSCAN labels as produced by the pipeline
    disk_burst_labels: list[int]
    hand_mask: Optional[np.ndarray] = None       # bin-level ground truth (A2/D5)
    truth_intervals: Optional[list] = None       # synthetic ground truth
    posteriors: Optional[np.ndarray] = None      # (n_units, n_bins) p(burst); NaN row = skipped unit
    rank_values: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.rank_values = self.X[:, self.feature_names.index(RANKING_FEATURE)]


def load_well(name: str, trace_dir: str) -> Optional[Well]:
    """Reconstruct a well's clustering space from its persisted debug trace."""
    p = Path(trace_dir) / "debug_trace.pkl"
    if not p.exists():
        logger.warning("%s: no debug_trace.pkl", name)
        return None
    with open(p, "rb") as fh:
        t = pickle.load(fh)
    if t.feature_matrix is None or t.scaler_mean is None:
        logger.warning("%s: trace has no feature matrix (well skipped upstream)", name)
        return None
    X = np.asarray(t.feature_matrix, dtype=float)
    mu = np.asarray(t.scaler_mean, dtype=float)
    sd = np.asarray(t.scaler_std, dtype=float)
    sd = np.where(sd < 1e-9, 1e-9, sd)
    return Well(
        name=name,
        X=X,
        feature_names=list(t.feature_names),
        Z=(X - mu) / sd,
        t_centers=np.asarray(t.t_centers, dtype=float),
        bins=np.asarray(t.bins, dtype=float) if t.bins is not None else np.asarray([]),
        bin_size=float(t.bin_size),
        disk_labels=np.asarray(t.hdbscan_labels, dtype=int),
        disk_burst_labels=[int(x) for x in (t.burst_labels or [])],
        posteriors=(np.asarray(t.posterior_matrix, dtype=float)
                    if getattr(t, "posterior_matrix", None) is not None else None),
    )


def discover_wells(which: str) -> list[tuple[str, str]]:
    """(name, trace_dir) pairs for the requested cohort.

    ``trace_dir`` of ``"synthetic:<spec>"`` is a generated culture rather than a
    path (see :func:`make_synthetic_well`).
    """
    out: list[tuple[str, str]] = []
    if which in ("main", "cx138"):
        for name, (d, _, _) in HAND_LABELS.items():
            out.append((name, d))
    if which in ("main", "cx169"):
        for d in sorted(Path(CX169).glob("rec*/well*/ml_burst_detection")):
            out.append((f"CX169.{d.parts[-3]}.{d.parts[-2]}", str(d)))
    if which in ("main", "synthetic"):
        out += [(f"SYNTH.{s}", f"synthetic:{s}") for s in SYNTHETIC_SPECS]
    return out


# Synthetic cultures with known burst intervals. Two burst rates, because the
# only failure mode a single rate cannot expose is a method whose behaviour
# depends on how much of the recording is burst.
SYNTHETIC_SPECS: dict[str, dict] = {
    "sparse": dict(n_units=30, duration_s=120.0, n_bursts=15, burst_duration_s=0.4,
                   burst_rate_hz=45.0, baseline_rate_hz=0.6, recruitment=0.8, seed=0),
    "dense": dict(n_units=30, duration_s=120.0, n_bursts=60, burst_duration_s=0.4,
                  burst_rate_hz=45.0, baseline_rate_hz=0.8, recruitment=0.7, seed=1),
}
# Kept short deliberately: ml_burst_features._cv_isi_and_lv_per_unit sweeps every
# (unit, bin) pair in Python, so feature construction is O(n_units x n_bins) and a
# 300 s / 40-unit culture takes many minutes. 120 s x 30 units is enough to carry
# 15-60 ground-truth bursts, which is what the scoring needs.


def make_synthetic_well(name: str, spec: str) -> Optional[Well]:
    """Generate a culture with known burst intervals and run the detector's
    front half on it, so every method is scored against real ground truth.

    This is the only non-circular anchor in the pilot: every other metric is
    computed from the same ``post_frac_gt_0_5`` signal the burst selector already
    keys on, so agreement with it is partly self-fulfilling.
    """
    from yuxin_mea.analysis.ml_burst_detector import MLBurstConfig, MLBurstTrace, compute_ml_bursts
    from yuxin_mea.analysis.synthetic_validation import generate_cascade_culture

    kw = dict(SYNTHETIC_SPECS[spec])
    n_bursts = int(kw.pop("n_bursts"))
    dur = float(kw["duration_s"])
    # Evenly spaced centres with a margin so no burst is clipped by the edges.
    centers = np.linspace(0.08 * dur, 0.92 * dur, n_bursts).tolist()
    ds = generate_cascade_culture(burst_centers_s=centers, **kw)

    cfg = MLBurstConfig(cluster_embedding_mode="none")  # the harness does its own UMAP
    tr = MLBurstTrace()
    try:
        compute_ml_bursts(ds.spike_times, cfg, tr)
    except Exception as exc:
        logger.warning("%s: detector failed on synthetic culture: %s", name, exc)
        return None
    if tr.feature_matrix is None or tr.scaler_mean is None:
        logger.warning("%s: synthetic culture produced no feature matrix", name)
        return None

    X = np.asarray(tr.feature_matrix, dtype=float)
    mu = np.asarray(tr.scaler_mean, dtype=float)
    sd = np.where(np.asarray(tr.scaler_std, dtype=float) < 1e-9, 1e-9,
                  np.asarray(tr.scaler_std, dtype=float))
    w = Well(
        name=name,
        X=X,
        feature_names=list(tr.feature_names),
        Z=(X - mu) / sd,
        t_centers=np.asarray(tr.t_centers, dtype=float),
        bins=np.asarray(tr.bins, dtype=float),
        bin_size=float(tr.bin_size),
        disk_labels=np.asarray(tr.hdbscan_labels, dtype=int),
        disk_burst_labels=[int(x) for x in (tr.burst_labels or [])],
    )
    w.truth_intervals = [(float(a), float(b)) for a, b in ds.burst_intervals]
    return w


# ---------------------------------------------------------------------------
# Embedding (cached -- UMAP with random_state is single-threaded, ~10-16 s/well)
# ---------------------------------------------------------------------------


def embed(M: np.ndarray, cache: Path, tag: str, **kw) -> np.ndarray:
    cache.mkdir(parents=True, exist_ok=True)
    # Key on the input's content, not just the well name: synthetic cultures are
    # regenerated from a spec, so a spec change must invalidate the cache. Keying
    # on the name alone silently returns an embedding of the wrong length.
    import hashlib
    h = hashlib.sha1(np.ascontiguousarray(M, dtype=np.float64)).hexdigest()[:12]
    f = cache / f"{tag}.{M.shape[0]}x{M.shape[1]}.{h}.npy"
    if f.exists():
        return np.load(f)
    import umap
    p = dict(UMAP_KW)
    p.update(kw)
    n = M.shape[0]
    p["n_components"] = int(min(p["n_components"], M.shape[1], max(2, n - 1)))
    p["n_neighbors"] = max(2, min(int(p["n_neighbors"]), n - 1))
    t0 = time.time()
    E = umap.UMAP(**p).fit_transform(M).astype(np.float32)
    logger.info("  umap %s: %d x %d in %.0fs", tag, *E.shape, time.time() - t0)
    np.save(f, E)
    return E


def run_hdbscan(E: np.ndarray, **kw) -> tuple[np.ndarray, Any]:
    import hdbscan
    p = dict(HDBSCAN_KW)
    p.update(kw)
    c = hdbscan.HDBSCAN(**p).fit(E)
    return np.asarray(c.labels_, dtype=int), c


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def rank_clusters(labels: np.ndarray, rank_values: np.ndarray) -> dict[int, float]:
    out = {int(c): float(rank_values[labels == c].mean())
           for c in sorted(set(int(x) for x in labels) - {-1})}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def select_burst_by_magnitude(labels: np.ndarray, rank_values: np.ndarray) -> list[int]:
    """The production selector, applied to whatever labelling a method produced."""
    cr = rank_clusters(labels, rank_values)
    if not cr:
        return []
    return _select_burst_clusters(labels, rank_values, cr, mad_scale=BURST_MAD_SCALE)


def identify_rest(labels: np.ndarray, X: np.ndarray, feature_names: list[str]) -> int:
    """Rest = the most silent cluster, tie-broken by occupancy.

    Same rule as scripts/prototype_trajectory_burst.py: pure ranking on
    ``participation``, no magnitude threshold, so it transfers across cultures.
    """
    pi = feature_names.index("participation")
    ids = sorted(set(int(c) for c in labels) - {-1})
    if not ids:
        return -1
    part = {c: float(X[labels == c, pi].mean()) for c in ids}
    occ = {c: int((labels == c).sum()) for c in ids}
    return min(ids, key=lambda c: (part[c], -occ[c]))


@dataclass
class MethodResult:
    name: str
    burst_mask: np.ndarray
    n_clusters: int
    n_objects: int          # distinct burst objects (target: 1-3, not 12)
    seconds: float
    aux: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Method: baseline (today's pipeline)
# ---------------------------------------------------------------------------


def m_baseline(w: Well, E: np.ndarray, **_) -> MethodResult:
    t0 = time.time()
    labels, _ = run_hdbscan(E)
    bl = select_burst_by_magnitude(labels, w.rank_values)
    mask = np.isin(labels, bl)
    return MethodResult("baseline", mask, len(set(labels[labels >= 0])), len(bl),
                        time.time() - t0, {"burst_labels": bl})


def m_baseline_disk(w: Well, E: np.ndarray, **_) -> MethodResult:
    """The labelling actually on disk -- guards against library drift between the
    production run and this refit."""
    mask = np.isin(w.disk_labels, w.disk_burst_labels)
    return MethodResult("on_disk", mask, len(set(w.disk_labels[w.disk_labels >= 0])),
                        len(w.disk_burst_labels), 0.0)


# ---------------------------------------------------------------------------
# Method: cluster-adjacency stitching
# ---------------------------------------------------------------------------


def stitch_clusters(
    labels: np.ndarray,
    E: np.ndarray,
    *,
    min_transition_rate: float = 0.02,
    spatial_alpha: float = 2.0,
) -> tuple[dict[int, int], dict]:
    """Merge clusters that are BOTH temporally consecutive AND spatially adjacent.

    Returns ``{cluster_id -> object_id}`` plus diagnostics.

    Temporal: ``(T[a,b] + T[b,a]) / min(n_a, n_b)`` where T counts bin-to-bin
    transitions. A trajectory visits its beads in sequence, so consecutive beads
    have a high rate; two unrelated dense regions do not.

    Spatial: centroid distance <= ``spatial_alpha`` x (median member radius of a
    + of b). Required so that a cluster the network merely *passes through* on
    the way somewhere else does not chain arbitrarily far across the manifold.
    """
    ids = sorted(set(int(c) for c in labels) - {-1})
    if not ids:
        return {}, {"n_edges": 0}
    idx = {c: i for i, c in enumerate(ids)}
    n = len(ids)

    counts = np.array([(labels == c).sum() for c in ids], dtype=float)
    cent = np.array([E[labels == c].mean(axis=0) for c in ids])
    radius = np.array([
        float(np.median(np.linalg.norm(E[labels == c] - cent[i], axis=1)))
        for i, c in enumerate(ids)
    ])

    # Transition counts between consecutive bins, ignoring noise bins.
    T = np.zeros((n, n))
    cur, nxt = labels[:-1], labels[1:]
    ok = (cur >= 0) & (nxt >= 0) & (cur != nxt)
    for a, b in zip(cur[ok], nxt[ok]):
        T[idx[int(a)], idx[int(b)]] += 1.0

    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    n_edges = 0
    for i in range(n):
        for j in range(i + 1, n):
            rate = (T[i, j] + T[j, i]) / max(min(counts[i], counts[j]), 1.0)
            if rate < min_transition_rate:
                continue
            d = float(np.linalg.norm(cent[i] - cent[j]))
            if d > spatial_alpha * (radius[i] + radius[j] + 1e-9):
                continue
            union(i, j)
            n_edges += 1

    roots = {find(i) for i in range(n)}
    root_to_obj = {r: k for k, r in enumerate(sorted(roots))}
    mapping = {ids[i]: root_to_obj[find(i)] for i in range(n)}
    return mapping, {"n_edges": n_edges, "n_input_clusters": n,
                     "n_objects_total": len(roots)}


def m_stitch(w: Well, E: np.ndarray, *, min_transition_rate: float = 0.02,
             spatial_alpha: float = 2.0, **_) -> MethodResult:
    t0 = time.time()
    labels, _ = run_hdbscan(E)
    mapping, diag = stitch_clusters(labels, E, min_transition_rate=min_transition_rate,
                                    spatial_alpha=spatial_alpha)
    obj = np.full_like(labels, -1)
    for c, o in mapping.items():
        obj[labels == c] = o
    bl = select_burst_by_magnitude(obj, w.rank_values)
    mask = np.isin(obj, bl)
    return MethodResult("stitch", mask, len(set(labels[labels >= 0])), len(bl),
                        time.time() - t0, {**diag, "burst_objects": bl,
                                           "object_labels": obj})


# ---------------------------------------------------------------------------
# Method: FLASC branch detection
# ---------------------------------------------------------------------------


def m_flasc(w: Well, E: np.ndarray, *, branch_method: str = "core",
            label_sides: bool = True, branch_mcs: int | None = None, **_) -> MethodResult:
    t0 = time.time()
    import hdbscan
    p = dict(HDBSCAN_KW)
    p.update(allow_single_cluster=True, branch_detection_data=True)
    c = hdbscan.HDBSCAN(**p).fit(E)
    bd = hdbscan.BranchDetector(
        branch_detection_method=branch_method,
        label_sides_as_branches=label_sides,
        min_cluster_size=branch_mcs,
    ).fit(c)
    labels = np.asarray(bd.labels_, dtype=int)
    bl = select_burst_by_magnitude(labels, w.rank_values)
    mask = np.isin(labels, bl)
    # centralities_ is 1/eccentricity: high == near the cluster core.
    cen = np.asarray(bd.centralities_, dtype=float)
    return MethodResult("flasc", mask, len(set(labels[labels >= 0])), len(bl),
                        time.time() - t0,
                        {"burst_branches": bl,
                         "centrality_burst": float(np.median(cen[mask])) if mask.any() else float("nan"),
                         "centrality_rest": float(np.median(cen[~mask])) if (~mask).any() else float("nan")})


# ---------------------------------------------------------------------------
# Method: local intrinsic dimension
# ---------------------------------------------------------------------------


def local_id(M: np.ndarray, *, n_neighbors: int = 50, estimator: str = "lPCA",
             n_jobs: int = 8) -> np.ndarray:
    """Per-point local intrinsic dimension.

    Sensitive to the ratio of noise scale to neighbourhood radius: too few
    neighbours and the estimate saturates at the ambient dimension. Reported for
    both the 25-D z-normed space and the 5-D embedding because UMAP's whole job
    is to distort local density, so the two answer different questions.
    """
    import skdim
    est = {"lPCA": skdim.id.lPCA, "TwoNN": skdim.id.TwoNN}[estimator]()
    d = est.fit_pw(np.asarray(M, dtype=float), n_neighbors=int(n_neighbors),
                   n_jobs=int(n_jobs)).dimension_pw_
    return np.nan_to_num(np.asarray(d, dtype=float), nan=0.0)


def cluster_coherence(labels: np.ndarray, c: int, *, min_run: int = 3) -> tuple[float, float]:
    """(mean run length, fraction of the cluster's bins in runs >= ``min_run``).

    Catches "junk type 1": isolated single-bin flickers that have burst-like
    magnitude but no temporal extent. Note this statistic is **confounded by
    fragmentation** -- when the trajectory is shattered into beads, each bead is
    occupied for one bin per traversal, so a genuine trajectory cluster also
    scores ~1. It is therefore only meaningful on merged objects, or on wells
    where clusters span whole events.
    """
    m = labels == c
    runs = _runs(m)
    if not runs:
        return 0.0, 0.0
    L = np.array([e - s for s, e in runs])
    return float(m.sum() / len(runs)), float(L[L >= min_run].sum() / max(m.sum(), 1))


def m_localid(w: Well, E: np.ndarray, *, n_neighbors: int = 50,
              estimator: str = "TwoNN", id_margin: float = 1.0, **_) -> MethodResult:
    """Select clusters that sit on a locally low-dimensional filament.

    Burst = magnitude candidates whose median local ID is below the **resting
    cluster's** local ID. Using rest as the reference makes the rule
    self-calibrating: no absolute dimension threshold to tune per culture, and
    the comparison is exactly the question being asked -- "is this cluster more
    filamentary than the dwelling manifold?"

    ``TwoNN`` rather than ``lPCA``: lPCA returns *integer* dimensions, so every
    cluster lands on 1/2/3/4/5 and a threshold rule is decided by ties. TwoNN is
    continuous and separates the same clusters with margin to spare.

    Measured in the **embedding**, not the 25-D feature space: feature-space ID
    saturates near the ambient dimension for both rest and burst (verified: 6-12
    vs 11-12 on CX138 D5) and carries no signal.
    """
    t0 = time.time()
    labels, _ = run_hdbscan(E)
    id_emb = local_id(E, n_neighbors=n_neighbors, estimator=estimator)
    id_feat = local_id(w.Z, n_neighbors=n_neighbors, estimator=estimator)

    cand = select_burst_by_magnitude(labels, w.rank_values)
    rest = identify_rest(labels, w.X, w.feature_names)
    id_rest = float(np.median(id_emb[labels == rest])) if rest >= 0 else float("inf")
    thr = float(id_margin) * id_rest
    keep = [c for c in cand if float(np.median(id_emb[labels == c])) < thr]
    if not keep and cand:
        keep = cand[:1]
    mask = np.isin(labels, keep)
    return MethodResult("localid", mask, len(set(labels[labels >= 0])), len(keep),
                        time.time() - t0,
                        {"id_rest": round(id_rest, 3),
                         "id_threshold": round(thr, 3),
                         "id_emb_burst": round(float(np.median(id_emb[mask])), 3) if mask.any() else float("nan"),
                         "id_feat_burst": round(float(np.median(id_feat[mask])), 3) if mask.any() else float("nan"),
                         "id_feat_rest": round(float(np.median(id_feat[labels == rest])), 3) if rest >= 0 else float("nan"),
                         "n_magnitude_candidates": len(cand),
                         "n_dropped": len(cand) - len(keep)})


# ---------------------------------------------------------------------------
# Method: ridge / elongation geometry
# ---------------------------------------------------------------------------


def cluster_elongation(P: np.ndarray, *, k: int = 10) -> tuple[float, float]:
    """(PCA anisotropy, geodesic/Euclidean ratio) for one cluster's points.

    Anisotropy = sqrt(lambda_1 / lambda_2): a filament has one dominant axis.
    Geodesic ratio = longest kNN-graph shortest path / max pairwise Euclidean
    distance: a *curved* filament has a geodesic much longer than its chord,
    which anisotropy alone misses.
    """
    if P.shape[0] < 5:
        return 0.0, 0.0
    C = P - P.mean(axis=0)
    ev = np.linalg.eigvalsh(np.cov(C, rowvar=False))[::-1]
    aniso = float(np.sqrt(max(ev[0], 1e-12) / max(ev[1], 1e-12))) if ev.size > 1 else 0.0

    from scipy.sparse.csgraph import shortest_path
    from sklearn.neighbors import kneighbors_graph
    n = P.shape[0]
    sub = P
    idx = None
    if n > 1500:  # cap the O(n^2) shortest-path cost
        idx = np.linspace(0, n - 1, 1500).astype(int)
        sub = P[idx]
    from scipy.sparse.csgraph import connected_components
    g = kneighbors_graph(sub, n_neighbors=min(k, sub.shape[0] - 1), mode="distance")
    # A kNN graph on a sparse cluster is often disconnected; measuring the
    # geodesic across components would silently compare unreachable points and
    # can yield a ratio below 1. Restrict to the largest component.
    ncomp, comp = connected_components(g, directed=False)
    if ncomp > 1:
        keep = comp == np.bincount(comp).argmax()
        if keep.sum() < 5:
            return aniso, 0.0
        sub = sub[keep]
        g = kneighbors_graph(sub, n_neighbors=min(k, sub.shape[0] - 1), mode="distance")
    D = shortest_path(g, directed=False)
    finite = D[np.isfinite(D)]
    geo = float(finite.max()) if finite.size else 0.0
    from scipy.spatial.distance import pdist
    euc = float(pdist(sub).max()) if sub.shape[0] > 1 else 1.0
    return aniso, (geo / max(euc, 1e-9))


def m_ridge(w: Well, E: np.ndarray, *, aniso_min: float = 1.5,
            geo_min: float = 1.3, **_) -> MethodResult:
    """Burst = magnitude candidates that are also geometrically filamentary."""
    t0 = time.time()
    labels, _ = run_hdbscan(E)
    cand = select_burst_by_magnitude(labels, w.rank_values)
    stats = {}
    keep = []
    for c in cand:
        a, g = cluster_elongation(E[labels == c])
        stats[int(c)] = (round(a, 2), round(g, 2))
        if a >= aniso_min or g >= geo_min:
            keep.append(c)
    if not keep and cand:
        keep = cand[:1]
    mask = np.isin(labels, keep)
    return MethodResult("ridge", mask, len(set(labels[labels >= 0])), len(keep),
                        time.time() - t0,
                        {"elongation": stats, "n_magnitude_candidates": len(cand)})


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------


def score(w: Well, r: MethodResult) -> dict:
    m = r.burst_mask
    rv = w.rank_values
    runs = _runs(m)
    run_lens = [e - s for s, e in runs]

    lo_half = rv <= np.median(rv)
    hi = rv > 0.5
    lo = rv < 0.1

    row: dict[str, Any] = {
        "well": w.name,
        "method": r.name,
        "n_clusters": r.n_clusters,
        "n_objects": r.n_objects,
        "burst_pct": round(100.0 * float(m.mean()), 2),
        "n_runs": len(runs),
        "med_run": int(np.median(run_lens)) if run_lens else 0,
        # Mandatory companion to n_objects: every method has a knob that drives
        # object count to 1 by swallowing the resting cluster. This catches that.
        "rest_contam": round(float(lo_half[m].mean()), 3) if m.any() else 0.0,
        "recall_hi": round(float(m[hi].mean()), 3) if hi.any() else float("nan"),
        "fpr_lo": round(float(m[lo].mean()), 3) if lo.any() else float("nan"),
        "secs": round(r.seconds, 1),
    }

    if w.hand_mask is not None:
        g = w.hand_mask
        inter = float((m & g).sum())
        union = float((m | g).sum())
        row["jacc_hand"] = round(inter / union, 3) if union else float("nan")
        row["prec_hand"] = round(inter / m.sum(), 3) if m.any() else float("nan")
        row["rec_hand"] = round(inter / g.sum(), 3) if g.any() else float("nan")

    if w.truth_intervals is not None and w.bins.size:
        from yuxin_mea.analysis.synthetic_validation import score_detection
        cands = _mask_to_candidates(m, w.bins)
        det = [(c["start"], c["end"]) for c in cands]
        s = score_detection(det, w.truth_intervals)
        row["prec_gt"] = round(float(s["precision"]), 3)
        row["rec_gt"] = round(float(s["recall"]), 3)
        row["f1_gt"] = round(float(s["f1"]), 3)

    return row


def m_coherence(w: Well, E: np.ndarray, *, min_frac: float = 0.10, **_) -> MethodResult:
    """Drop magnitude candidates with no temporal extent (single-bin flickers)."""
    t0 = time.time()
    labels, _ = run_hdbscan(E)
    cand = select_burst_by_magnitude(labels, w.rank_values)
    stats = {int(c): [round(x, 2) for x in cluster_coherence(labels, c)] for c in cand}
    keep = [c for c in cand if stats[int(c)][1] >= min_frac]
    if not keep and cand:
        keep = cand[:1]
    mask = np.isin(labels, keep)
    return MethodResult("coherence", mask, len(set(labels[labels >= 0])), len(keep),
                        time.time() - t0, {"coherence": stats,
                                           "n_magnitude_candidates": len(cand)})


def m_eps(w: Well, E: np.ndarray, *, eps: float = 0.5, **_) -> MethodResult:
    """Today's pipeline with ``cluster_selection_epsilon`` raised off 0.0.

    The cheapest available lever: it cuts cluster count ~7x and eliminates the
    noise class, but it coarsens rest and trajectory alike, so it is a
    complement to a structural method, not a substitute.
    """
    t0 = time.time()
    labels, _ = run_hdbscan(E, cluster_selection_epsilon=float(eps))
    bl = select_burst_by_magnitude(labels, w.rank_values)
    mask = np.isin(labels, bl)
    return MethodResult(f"eps{eps:g}", mask, len(set(labels[labels >= 0])), len(bl),
                        time.time() - t0, {"burst_labels": bl})


def apply_min_duration(mask: np.ndarray, bin_size: float, min_duration_s: float) -> np.ndarray:
    """Delete contiguous burst runs shorter than ``min_duration_s``.

    Expressed in **seconds**, not bins: ``bin_size`` is adaptive per well
    (median log-ISI clamped to 10-30 ms), so a threshold in bins would mean
    different things in different wells.

    Why this and not the per-cluster coherence statistic: a run-level filter is
    indifferent to how the trajectory fragments across clusters. The per-cluster
    version is confounded -- a bead on a shattered trajectory scores ~0 however
    real it is -- which is why it wants eps=0 on one well and eps=0.5 on another.
    The run filter needs no such compensation.

    Note the pipeline's ``temporal_merge`` already closes small *gaps*
    (``closing_bins``); nothing currently removes short *events*.
    """
    min_bins = max(1, int(round(float(min_duration_s) / max(float(bin_size), 1e-9))))
    if min_bins <= 1:
        return mask
    out = mask.copy()
    for s, e in _runs(mask):
        if (e - s) < min_bins:
            out[s:e] = False
    return out


def m_runfilter(w: Well, E: np.ndarray, *, min_duration_s: float = 0.09, **_) -> MethodResult:
    """Today's selection, minus events too short to be a network burst."""
    t0 = time.time()
    labels, _ = run_hdbscan(E)
    bl = select_burst_by_magnitude(labels, w.rank_values)
    mask = apply_min_duration(np.isin(labels, bl), w.bin_size, min_duration_s)
    return MethodResult("runfilter", mask, len(set(labels[labels >= 0])), len(bl),
                        time.time() - t0, {"min_duration_s": min_duration_s})


def m_recommended(w: Well, E: np.ndarray, *, eps: float = 0.25,
                  min_duration_s: float = 0.09, id_gate: bool = False,
                  n_neighbors: int = 50, id_margin: float = 1.0, **_) -> MethodResult:
    """epsilon + minimum event duration. The ID gate is opt-in and OFF by default.

    Validated across the 10 CX169 wells on recall over ``post_frac > 0.5`` bins:

    ========================  ==============  ===========  =============
    config                    median recall   min recall   wells < 0.7
    ========================  ==============  ===========  =============
    baseline                  0.963           0.765        0
    eps 0.25 + duration       0.998           0.889        0
    eps 0.25 + ID + duration  0.994           0.066        1
    ID + duration (eps 0)     0.888           0.498        2
    ========================  ==============  ===========  =============

    Every configuration containing the ID gate has a catastrophic minimum. On
    CX169 well003 it takes recall from 0.963 to 0.066 -- the rule "median local
    ID strictly below the resting cluster's" carries no margin, so when epsilon
    merges clusters such that rest lands at the low end of the ID range, nearly
    every burst cluster fails and only the top-1 fallback survives.

    The gate is kept because it is the *only* term that fixes the
    diffuse-dwelling-blob family (CX138 D5: Jaccard 0.122 -> 0.534), but it needs
    a margin or a floor before it can be on by default.
    """
    t0 = time.time()
    if id_gate:
        r = m_localid(w, E, n_neighbors=n_neighbors, estimator="TwoNN",
                      id_margin=id_margin)
        labels_n, sel_n, aux = r.n_clusters, r.n_objects, dict(r.aux)
        base = r.burst_mask
    else:
        labels, _ = run_hdbscan(E, cluster_selection_epsilon=float(eps))
        bl = select_burst_by_magnitude(labels, w.rank_values)
        base = np.isin(labels, bl)
        labels_n, sel_n, aux = len(set(labels[labels >= 0])), len(bl), {"burst_labels": bl}
    mask = apply_min_duration(base, w.bin_size, min_duration_s)
    return MethodResult("recommended", mask, labels_n, sel_n, time.time() - t0,
                        {**aux, "eps": eps, "min_duration_s": min_duration_s,
                         "id_gate": id_gate})


def m_combo(w: Well, E: np.ndarray, *, eps: float = 0.5, n_neighbors: int = 50,
            id_margin: float = 1.0, min_frac: float = 0.10, **_) -> MethodResult:
    """Magnitude candidates filtered by BOTH structural tests.

    The two junk families are disjoint and each needs its own test:
      * "diffuse dwelling blob" -- burst-ish magnitude, huge occupancy, part of
        the resting manifold. Caught by local ID (>= rest's ID), missed by
        coherence (it is temporally contiguous).
      * "single-bin flicker" -- burst-ish magnitude, no temporal extent. Caught
        by coherence, missed by local ID (it is locally low-dimensional).

    A cluster is rejected if it fails EITHER test. ``eps`` defaults to 0.5 and
    is NOT optional here: ``cluster_coherence`` is confounded by fragmentation
    (a bead on a shattered trajectory is occupied one bin per traversal and
    scores ~0 however real it is), so the coherence test is only meaningful once
    epsilon has merged the beads into clusters that span whole events. Running
    this with ``eps=0`` rejects genuine trajectory clusters -- verified on CX138
    D5, where real clusters 7, 8 and 13 score 0.00-0.03 at eps=0.
    """
    t0 = time.time()
    labels, _ = run_hdbscan(E, cluster_selection_epsilon=float(eps))
    id_emb = local_id(E, n_neighbors=n_neighbors, estimator="TwoNN")
    cand = select_burst_by_magnitude(labels, w.rank_values)
    rest = identify_rest(labels, w.X, w.feature_names)
    id_rest = float(np.median(id_emb[labels == rest])) if rest >= 0 else float("inf")
    keep = []
    for c in cand:
        if float(np.median(id_emb[labels == c])) >= float(id_margin) * id_rest:
            continue
        if cluster_coherence(labels, c)[1] < min_frac:
            continue
        keep.append(c)
    if not keep and cand:
        keep = cand[:1]
    mask = np.isin(labels, keep)
    return MethodResult("combo", mask, len(set(labels[labels >= 0])), len(keep),
                        time.time() - t0,
                        {"id_rest": round(id_rest, 3), "n_magnitude_candidates": len(cand)})


METHODS: dict[str, Callable[..., MethodResult]] = {
    "on_disk": m_baseline_disk,
    "baseline": m_baseline,
    "eps": m_eps,
    "stitch": m_stitch,
    "flasc": m_flasc,
    "localid": m_localid,
    "coherence": m_coherence,
    "ridge": m_ridge,
    "combo": m_combo,
    "runfilter": m_runfilter,
    "recommended": m_recommended,
}


def print_table(rows: list[dict]) -> str:
    if not rows:
        return "(no rows)"
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    out = ["  ".join(c.rjust(widths[c]) for c in cols)]
    out.append("  ".join("-" * widths[c] for c in cols))
    for r in rows:
        out.append("  ".join(str(r.get(c, "")).rjust(widths[c]) for c in cols))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def process_well(name: str, trace_dir: str, out: Path, methods: list[str],
                 velocity_weights: list[float]) -> tuple[list[dict], dict]:
    if trace_dir.startswith("synthetic:"):
        w = make_synthetic_well(name, trace_dir.split(":", 1)[1])
    else:
        w = load_well(name, trace_dir)
    if w is None:
        return [], {}
    if name in HAND_LABELS:
        _, real, _junk = HAND_LABELS[name]
        w.hand_mask = np.isin(w.disk_labels, sorted(real))

    cache = out / "emb"
    E1 = embed(w.Z, cache, f"{name}.pass1")

    rows = [score(w, METHODS[m](w, E1)) for m in methods]

    # Velocity block + two-pass UMAP, swept over the block's relative weight.
    V, vnames = build_velocity_features(w.Z)
    corr = correlation_with_existing(V, vnames, w.X, w.feature_names)
    for wt in velocity_weights:
        Vs = scale_velocity_block(V, w.Z.shape[1], wt)
        E2 = embed(np.hstack([w.Z, Vs]), cache, f"{name}.pass2.w{wt:g}")
        for m in methods:
            r = METHODS[m](w, E2)
            if r.name == "on_disk":
                continue
            row = score(w, r)
            row["method"] = f"{r.name}+vel{wt:g}"
            rows.append(row)

    return rows, {"velocity_corr": corr, "velocity_names": vnames}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="scratch dir for caches + results")
    p.add_argument("--wells", default="main",
                   choices=["main", "cx138", "cx169", "synthetic"])
    p.add_argument("--methods", nargs="+", default=list(METHODS))
    p.add_argument("--velocity-weights", nargs="*", type=float, default=[0.1, 0.25, 1.0])
    p.add_argument("--limit", type=int, default=0, help="cap number of wells (0 = all)")
    p.add_argument("--log-level", default="INFO")
    a = p.parse_args(argv)

    logging.basicConfig(level=a.log_level, format="%(asctime)s %(levelname)s %(message)s")
    a.out.mkdir(parents=True, exist_ok=True)

    wells = discover_wells(a.wells)
    if a.limit:
        wells = wells[: a.limit]
    logger.info("%d wells, methods=%s, velocity weights=%s",
                len(wells), a.methods, a.velocity_weights)

    all_rows: list[dict] = []
    extras: dict[str, Any] = {}
    for name, d in wells:
        logger.info("== %s ==", name)
        try:
            rows, extra = process_well(name, d, a.out, a.methods, a.velocity_weights)
        except Exception as exc:  # keep the sweep alive; a dead well is data too
            logger.exception("%s failed: %s", name, exc)
            continue
        all_rows += rows
        if extra:
            extras[name] = extra

    if not all_rows:
        logger.error("no results")
        return 1

    import pandas as pd
    df = pd.DataFrame(all_rows)
    df.to_csv(a.out / "scorecard.csv", index=False)
    with open(a.out / "extras.json", "w") as fh:
        json.dump(extras, fh, indent=2, default=str)

    num = df.select_dtypes("number").columns
    summary = df.groupby("method")[list(num)].median().reset_index()
    summary.to_csv(a.out / "scorecard_summary.csv", index=False)

    print("\n===== PER-WELL =====")
    print(print_table(all_rows))
    print("\n===== MEDIAN ACROSS WELLS =====")
    print(print_table(summary.round(3).to_dict("records")))
    print(f"\nwrote {a.out}/scorecard.csv  {a.out}/scorecard_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
