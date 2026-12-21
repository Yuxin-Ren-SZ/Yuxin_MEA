"""Which bin features shape the ML-burst UMAP feature space, and which separate clusters.

The ML burst detector (``ml_burst_detection``, ``cluster_embedding_mode="umap"``)
builds a 26-column per-bin feature matrix, z-normalises it against background
bins, embeds it with UMAP (5-D, k=30, euclidean) and clusters the embedding with
HDBSCAN. UMAP has no loadings, so "feature contribution" is measured on what UMAP
actually consumes — the k-nearest-neighbour graph of the z-normed matrix:

* **kNN ablation** — drop one feature (or a whole feature family), rebuild the
  k=30 graph, and score ``1 − neighbour retention``. Retention is tie-robust: a
  baseline neighbour counts as kept when it still sits within the new k-th
  neighbour radius (silent bins are often exact duplicates, so plain neighbour
  identity would be arbitrary under ties).
* **η²** — fraction of a feature's variance explained by HDBSCAN cluster
  identity (noise excluded): how strongly the feature differs between clusters.
* **z-spread** — std of the background-z-normed feature over all bins: its share
  of the euclidean distance budget (``inspect_ml_bursts._feature_spread``).

Known upstream defect: ``FF0`` and ``FF1`` are bit-identical on disk, so they are
ablated together as one row ``FF0≡FF1`` (dropping either alone shows ~0).

Two subcommands::

    # Static figure, pooled over every completed well (cached per-well table).
    python scripts/umap_feature_attribution.py importance --config pipeline_config_local.json --workers 12

    # Interactive two-cluster separation explorer (self-contained HTML).
    python scripts/umap_feature_attribution.py separation --config pipeline_config_local.json \
        [--wells CX118/260607/T003346/Network/000014/rec0000/well000 ...] [--n-auto 12]

Outputs land in ``<analysis_root>/figures/umap_feature_importance/`` by default.
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

logger = logging.getLogger("umap_feature_attribution")

ML_TASK = "ml_burst_detection"
K_NEIGHBORS = 30          # matches the detector's umap_n_neighbors
MAX_BINS_KNN = 4000       # per-well subsample for the ablation graphs
SD_FLOOR = 1e-6           # matches _znorm_with_stats / _znorm_from_trace

FAMILIES: dict[str, list[str]] = {
    "HMM posterior": ["post_frac_gt_0_5", "post_mean", "post_std", "post_q90", "post_entropy"],
    "Population rate": ["PFR", "participation"],
    "Fano factor": ["FF0", "FF1", "FF2", "FF3"],
    "HMM LLR": ["llr_hmm_mean", "llr_hmm_std", "llr_hmm_q90"],
    "Inverted ISI": ["inv_isi_mean", "inv_isi_std"],
    "ISI irregularity": ["cv_isi_mean", "lv_mean"],
    "ΔFR vs λ_bg": ["dfr_unit_mean", "dfr_unit_std"],
    "Temporal derivative": ["dPFR_short", "dPFR_long", "dParticipation_short",
                            "dParticipation_long", "dLLR_short", "dLLR_long"],
}
FEATURE_FAMILY = {f: fam for fam, feats in FAMILIES.items() for f in feats}
# Okabe-Ito, one colour per family.
FAMILY_COLORS = {
    "HMM posterior": "#0072B2",
    "Population rate": "#D55E00",
    "Fano factor": "#009E73",
    "HMM LLR": "#56B4E9",
    "Inverted ISI": "#E69F00",
    "ISI irregularity": "#CC79A7",
    "ΔFR vs λ_bg": "#000000",
    "Temporal derivative": "#808080",
}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _resolve_roots(config_path: Path) -> tuple[Path, Path]:
    cfg = json.loads(config_path.read_text())
    analysis_root = Path(cfg["global"]["analysis_root"])
    ml_root = cfg.get("tasks", {}).get(ML_TASK, {}).get("output_root")
    ml_root = Path(ml_root) if ml_root else analysis_root / "ml_burst_data_umap"
    return analysis_root, ml_root


def _collect_traces(analysis_root: Path, ml_root: Path) -> list[tuple[str, Path]]:
    """(well_key, debug_trace path) for every well whose ML task is complete."""
    cache = json.loads((analysis_root / "pipeline_cache.json").read_text())
    out = []
    for entry in cache.values():
        if (entry.get("tasks") or {}).get(ML_TASK, {}).get("status") != "complete":
            continue
        key = f"{entry['recording_key']}/{entry['well_id']}"
        p = ml_root / key / ML_TASK / "debug_trace.pkl"
        if p.exists():
            out.append((key, p))
    return sorted(out)


def _load_trace(path: Path):
    with path.open("rb") as fh:
        return pickle.load(fh)


def _znorm(trace) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(Z, X_raw, names): the background-z-normed matrix HDBSCAN/UMAP saw."""
    X = np.asarray(trace.feature_matrix, dtype=float)
    mu = np.asarray(trace.scaler_mean, dtype=float)
    sd = np.asarray(trace.scaler_std, dtype=float)
    sd = np.where(sd < SD_FLOOR, 1.0, sd)
    names = list(trace.feature_names)
    return (X - mu) / sd, X, names


def _burst_set(trace) -> set[int]:
    labels = getattr(trace, "burst_labels", None) or []
    if labels:
        return {int(c) for c in labels if int(c) >= 0}
    bl = getattr(trace, "burst_label", None)
    return {int(bl)} if bl is not None and int(bl) >= 0 else set()


def _ablation_units(names: list[str], Z: np.ndarray) -> list[tuple[str, list[int]]]:
    """One unit per feature, with bit-identical columns merged into one unit."""
    units: list[tuple[str, list[int]]] = []
    seen: set[int] = set()
    for i, n in enumerate(names):
        if i in seen:
            continue
        group = [i] + [j for j in range(i + 1, len(names))
                       if j not in seen and np.array_equal(Z[:, i], Z[:, j])]
        seen.update(group)
        units.append(("≡".join(names[j] for j in group), group))
    return units


# --------------------------------------------------------------------------- #
# Per-well importance
# --------------------------------------------------------------------------- #
def _knn(Z: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact k-NN (self excluded). Uses difference-based cdist rather than
    sklearn's ‖a‖²+‖b‖²−2ab expansion, which loses ~1e-3 relative precision when
    background-z values reach the hundreds and would break the retention test."""
    from scipy.spatial.distance import cdist

    D = cdist(Z, Z)
    np.fill_diagonal(D, np.inf)
    idx = np.argpartition(D, k - 1, axis=1)[:, :k]
    dist = np.take_along_axis(D, idx, axis=1)
    order = np.argsort(dist, axis=1)
    return np.take_along_axis(dist, order, axis=1), np.take_along_axis(idx, order, axis=1)


def _retention(Z_new: np.ndarray, base_idx: np.ndarray, k: int) -> float:
    """Mean fraction of baseline neighbours still inside the new k-NN radius."""
    new_dist, _ = _knn(Z_new, k)
    radius = new_dist[:, -1]
    rows = np.arange(Z_new.shape[0])[:, None]
    d_base = np.linalg.norm(Z_new[rows] - Z_new[base_idx], axis=2)
    return float((d_base <= radius[:, None] * (1 + 1e-9) + 1e-12).mean())


def _eta_squared(Z: np.ndarray, labels: np.ndarray) -> np.ndarray:
    keep = labels >= 0
    if len(np.unique(labels[keep])) < 2:
        return np.full(Z.shape[1], np.nan)
    Zk, lk = Z[keep], labels[keep]
    grand = Zk.mean(axis=0)
    ss_tot = ((Zk - grand) ** 2).sum(axis=0)
    ss_between = np.zeros(Z.shape[1])
    for c in np.unique(lk):
        m = lk == c
        ss_between += m.sum() * (Zk[m].mean(axis=0) - grand) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ss_tot > 0, ss_between / ss_tot, np.nan)


def well_importance(well_key: str, path: str, k: int = K_NEIGHBORS,
                    max_bins: int = MAX_BINS_KNN, sanity: bool = False) -> list[dict]:
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        trace = _load_trace(Path(path))
        if trace.feature_matrix is None:
            return []  # detector stopped before clustering (too few fit units)
        Z, _, names = _znorm(trace)
        n = Z.shape[0]
        labels = (np.full(n, -1) if trace.hdbscan_labels is None
                  else np.asarray(trace.hdbscan_labels, dtype=int))
        if n < 3 * k:
            return []
        rng = np.random.default_rng(0)
        sub = np.sort(rng.choice(n, size=min(n, max_bins), replace=False))
        Zs = Z[sub]
        _, base_idx = _knn(Zs, k)

        base = {
            "well_key": well_key, "sample": well_key.split("/")[0],
            "n_bins": n, "n_clusters": int(len(set(labels[labels >= 0].tolist()))),
            "decision": str(getattr(trace, "cluster_decision", "")),
        }
        rows: list[dict] = []
        eta2 = _eta_squared(Z, labels)
        spread = Z.std(axis=0)
        cols = np.arange(Zs.shape[1])
        for unit, idxs in _ablation_units(names, Z):
            keep = np.setdiff1d(cols, idxs)
            rows.append({**base, "level": "feature", "unit": unit,
                         "family": FEATURE_FAMILY.get(names[idxs[0]], "other"),
                         "knn_importance": 1.0 - _retention(Zs[:, keep], base_idx, k),
                         "eta2": float(eta2[idxs[0]]),
                         "z_spread": float(spread[idxs[0]])})
        for fam, feats in FAMILIES.items():
            idxs = [names.index(f) for f in feats if f in names]
            keep = np.setdiff1d(cols, idxs)
            rows.append({**base, "level": "family", "unit": fam, "family": fam,
                         "knn_importance": 1.0 - _retention(Zs[:, keep], base_idx, k),
                         "eta2": np.nan, "z_spread": np.nan})
        if sanity:
            # Ablating nothing must retain every neighbour; a constant column adds
            # no distance, so ablating it must also be exactly 0.
            rows.append({**base, "level": "sanity", "unit": "drop-nothing",
                         "family": "sanity",
                         "knn_importance": 1.0 - _retention(Zs, base_idx, k),
                         "eta2": np.nan, "z_spread": np.nan})
            Zc = np.column_stack([Zs, np.full(len(Zs), 3.0)])
            _, idx_c = _knn(Zc, k)
            rows.append({**base, "level": "sanity", "unit": "constant-column",
                         "family": "sanity",
                         "knn_importance": 1.0 - _retention(Zs, idx_c, k),
                         "eta2": np.nan, "z_spread": np.nan})
        return rows


def compute_importance(traces: list[tuple[str, Path]], workers: int) -> pd.DataFrame:
    rows: list[dict] = []
    failed = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(well_importance, key, str(p)): key for key, p in traces}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                rows.extend(fut.result())
            except Exception as exc:  # one bad trace must not kill the batch
                failed += 1
                logger.warning("%s failed: %s", futs[fut], exc)
            if i % 50 == 0 or i == len(futs):
                logger.info("importance: %d/%d wells (%d failed)", i, len(futs), failed)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Static figure
# --------------------------------------------------------------------------- #
def plot_importance(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from report.report_style import apply_style, caption

    apply_style()
    feat = df[df["level"] == "feature"]
    fam = df[df["level"] == "family"]
    n_wells = feat["well_key"].nunique()

    order = (feat.groupby("unit")["knn_importance"].median().sort_values().index.tolist())
    fam_order = (fam.groupby("unit")["knn_importance"].median().sort_values().index.tolist())
    unit_family = feat.drop_duplicates("unit").set_index("unit")["family"].to_dict()

    fig = plt.figure(figsize=(7.2, 6.4))
    outer = fig.add_gridspec(2, 1, height_ratios=[3.2, 1.25], hspace=0.32)
    top_gs = outer[0].subgridspec(1, 3, wspace=0.12)
    bot_gs = outer[1].subgridspec(1, 2, width_ratios=[1.7, 1.0], wspace=0.75)
    axes = [fig.add_subplot(top_gs[0, 0])]
    axes += [fig.add_subplot(top_gs[0, j], sharey=axes[0]) for j in (1, 2)]
    ax_fam = fig.add_subplot(bot_gs[0, 0])
    ax_rank = fig.add_subplot(bot_gs[0, 1])

    def _iqr_rows(ax, data: pd.DataFrame, col: str, units: list[str], colors: list[str]):
        g = data.groupby("unit")[col]
        q1, med, q3 = g.quantile(0.25), g.median(), g.quantile(0.75)
        p10, p90 = g.quantile(0.10), g.quantile(0.90)
        y = np.arange(len(units))
        for yi, u, c in zip(y, units, colors):
            ax.plot([p10[u], p90[u]], [yi, yi], color=c, lw=0.7, alpha=0.45,
                    solid_capstyle="butt")
            ax.plot([q1[u], q3[u]], [yi, yi], color=c, lw=3.2, alpha=0.85,
                    solid_capstyle="butt")
            ax.plot(med[u], yi, "o", ms=3.4, mfc="white", mec=c, mew=1.0, zorder=3)
        return y

    colors = [FAMILY_COLORS.get(unit_family[u], "#808080") for u in order]
    titles = [("knn_importance", "a  Input-graph sensitivity",
               "1 − neighbour retention (k=30)"),
              ("eta2", "b  Cluster separation", "η² (variance explained by cluster)"),
              ("z_spread", "c  Distance budget", "std of background-z feature")]
    for ax, (col, title, xlabel) in zip(axes, titles):
        y = _iqr_rows(ax, feat, col, order, colors)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", lw=0.3, color="0.88")
        ax.set_axisbelow(True)
    axes[2].set_xscale("log")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(order)
    for lab, u in zip(axes[0].get_yticklabels(), order):
        lab.set_color(FAMILY_COLORS.get(unit_family[u], "#333333"))
    for ax in axes[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)
    axes[0].set_ylim(-0.7, len(order) - 0.3)

    fam_colors = [FAMILY_COLORS[u] for u in fam_order]
    yf = _iqr_rows(ax_fam, fam, "knn_importance", fam_order, fam_colors)
    ax_fam.set_yticks(yf)
    ax_fam.set_yticklabels(fam_order)
    for lab, u in zip(ax_fam.get_yticklabels(), fam_order):
        lab.set_color(FAMILY_COLORS[u])
    ax_fam.set_title("d  Family-level ablation (drop whole family)", loc="left",
                     fontweight="bold")
    ax_fam.set_xlabel("1 − neighbour retention (k=30)")
    ax_fam.grid(axis="x", lw=0.3, color="0.88")
    ax_fam.set_axisbelow(True)

    # e: how often each family holds the single most important feature per well.
    top = (feat.loc[feat.groupby("well_key")["knn_importance"].idxmax(), "family"]
           .value_counts(normalize=True).reindex(list(FAMILIES)).fillna(0.0)
           .sort_values())
    ax_rank.barh(np.arange(len(top)), top.values,
                 color=[FAMILY_COLORS[f] for f in top.index], height=0.65)
    ax_rank.set_yticks(np.arange(len(top)))
    ax_rank.set_yticklabels(top.index, fontsize=6)
    ax_rank.set_xlabel("fraction of wells")
    ax_rank.set_title("e  Top-ranked feature's family", loc="left", fontweight="bold")
    ax_rank.set_xlim(0, max(0.05, float(top.max()) * 1.2))
    for yi, v in enumerate(top.values):
        ax_rank.text(v, yi, f" {v:.0%}", va="center", fontsize=6, color="0.3")

    legend = [Line2D([0], [0], color="0.3", lw=3.2, label="IQR"),
              Line2D([0], [0], color="0.3", lw=0.7, alpha=0.5, label="10–90th pct"),
              Line2D([0], [0], marker="o", ls="", mfc="white", mec="0.3", label="median")]
    axes[2].legend(handles=legend, loc="lower right", fontsize=6)

    by_sample = feat.groupby("sample")["well_key"].nunique().to_dict()
    sample_txt = ", ".join(f"{s} n={v}" for s, v in sorted(by_sample.items()))
    fig.suptitle("Which bin features shape the ML-burst UMAP feature space",
                 x=0.06, ha="left", fontsize=10, fontweight="bold", y=0.995)
    caption(fig, (
        f"Per-well statistics pooled over {n_wells} wells ({sample_txt}); bars = "
        "IQR, whiskers = 10–90th percentile, dot = median. Each well has its own "
        "UMAP, so importances (not coordinates) are pooled. (a) UMAP consumes the "
        "k=30 nearest-neighbour graph of the background-z-normed 26-D matrix; each "
        "feature is dropped, the graph rebuilt on ≤4000 bins, and importance = "
        "fraction of neighbours lost (tie-robust radius test). Correlated features "
        "mask each other under single-feature ablation, so (d) also drops whole "
        "families. FF0 and FF1 are bit-identical upstream and ablated together; "
        "because UMAP saw that column twice, its distance weight is doubled, which "
        "inflates the FF0≡FF1 row in (a) and the Fano-factor share in (e) — an "
        "artefact of the upstream bug, not evidence that short-scale Fano matters. "
        "This measures UMAP's input, not the final partition: refitting the "
        "detector's 5-D UMAP+HDBSCAN on 3 wells with the top, a middle and the "
        "bottom feature dropped changed fine cluster labels non-monotonically "
        "(ARI 0.44–0.97 vs stored; a no-drop refit reproduces them exactly), "
        "while burst-bin calls stayed stable (Jaccard 0.89–0.99). "
        "(b) η² = share of the feature's variance explained by HDBSCAN cluster "
        "identity (noise bins excluded). (c) Std of the background-z-normed "
        "feature, i.e. its share of the euclidean distance budget (log axis). "
        "Features whose resting-bin variance is near zero (llr_hmm_q90, posterior "
        "quantiles) get inflated z-scales, yet a large spread does not imply a "
        "large kNN effect when it comes from a heavy tail of few bins. (e) Family "
        "of each well's single most important feature under (a)."
    ))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "pdf", "svg"):
        p = out_dir / f"umap_feature_importance.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.12)
        paths.append(p)
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------- #
# Interactive two-cluster separation
# --------------------------------------------------------------------------- #
def _auc(a: np.ndarray, b: np.ndarray) -> float:
    """P(A > B) + ½P(A = B) via the Mann–Whitney U statistic."""
    from scipy.stats import rankdata

    if len(a) == 0 or len(b) == 0:
        return float("nan")
    r = rankdata(np.concatenate([a, b]))
    u = r[: len(a)].sum() - len(a) * (len(a) + 1) / 2.0
    return float(u / (len(a) * len(b)))


def well_separation(well_key: str, path: Path, max_points: int = 3000,
                    stats_per_cluster: tuple[int, int] = (40, 150),
                    stats_total: int = 5000) -> dict:
    """Everything the explorer needs for one well, as plain JSON-able data.

    Wells carry 10–90 HDBSCAN clusters, so pair statistics are not precomputed.
    Instead each cluster ships its sufficient statistics (n, mean, M2 over *all*
    of its bins) and the page derives exact Cohen's d / Δ for any pair or union.
    AUC needs the samples: it is exact for the burst/rest/noise unions (computed
    here) and estimated from a cluster-stratified subsample otherwise.
    """
    import umap  # type: ignore

    trace = _load_trace(path)
    Z, X, names = _znorm(trace)
    labels = np.asarray(trace.hdbscan_labels, dtype=int)
    bset = _burst_set(trace)

    clusters = sorted(set(labels.tolist()))  # includes −1 (noise) if present
    table = []
    for c in clusters:
        m = labels == c
        z = Z[m]
        table.append({
            "c": int(c), "n": int(m.sum()),
            "kind": "noise" if c < 0 else ("burst" if c in bset else "rest"),
            "mean": np.round(z.mean(axis=0), 5).tolist(),
            "m2": np.round(((z - z.mean(axis=0)) ** 2).sum(axis=0), 5).tolist(),
            "raw": X[m].mean(axis=0).tolist(),
        })

    burst_mask = np.isin(labels, list(bset))
    rest_mask = (labels >= 0) & ~burst_mask
    unions = {"BURST": burst_mask, "REST": rest_mask, "NOISE": labels < 0}
    exact_auc = {}
    for a, b in (("BURST", "REST"), ("BURST", "NOISE"), ("REST", "NOISE")):
        ma, mb = unions[a], unions[b]
        if ma.any() and mb.any():
            exact_auc[f"{a}|{b}"] = np.round(
                [_auc(Z[ma, j], Z[mb, j]) for j in range(Z.shape[1])], 4).tolist()

    # Cluster-stratified sample for AUC estimates + violins: every cluster keeps
    # between lo and hi bins (proportional to size), so small clusters count.
    rng = np.random.default_rng(0)
    lo, hi = stats_per_cluster
    budget = max(stats_total, lo * len(clusters))
    keep: list[np.ndarray] = []
    for c in clusters:
        idx = np.flatnonzero(labels == c)
        take = int(np.clip(round(budget * len(idx) / len(labels)), lo, hi))
        keep.append(rng.choice(idx, size=min(take, len(idx)), replace=False))
    sidx = np.sort(np.concatenate(keep))

    # 2-D UMAP for display only (same settings as inspect_ml_bursts).
    n = Z.shape[0]
    stride = max(1, int(np.ceil(n / max_points)))
    kept = np.arange(0, n, stride)[:max_points]
    coords = umap.UMAP(n_components=2, n_neighbors=min(30, len(kept) - 1),
                       min_dist=0.05, metric="euclidean",
                       random_state=42).fit_transform(Z[kept])
    return {
        "key": well_key,
        "decision": str(getattr(trace, "cluster_decision", "")),
        "n_bins": int(n),
        "bin_size_s": float(getattr(trace, "bin_size", float("nan"))),
        "clusters": table,
        "exact_auc": exact_auc,
        "pts": {
            "x": np.round(coords[:, 0], 3).tolist(),
            "y": np.round(coords[:, 1], 3).tolist(),
            "label": labels[kept].tolist(),
        },
        "sample": {
            "label": labels[sidx].tolist(),
            "z": np.round(Z[sidx], 3).T.tolist(),  # feature-major
        },
        "names": names,
    }


def _auto_pick(traces: list[tuple[str, Path]], n_pick: int, seed: int = 7) -> list[tuple[str, Path]]:
    """Sample wells with ≥3 clusters and a non-empty burst set, balanced by sample."""
    rng = np.random.default_rng(seed)
    by_sample: dict[str, list] = {}
    for key, p in traces:
        by_sample.setdefault(key.split("/")[0], []).append((key, p))
    picked: list[tuple[str, Path]] = []
    per = max(1, int(np.ceil(n_pick / max(1, len(by_sample)))))
    for sample, items in sorted(by_sample.items()):
        order = rng.permutation(len(items))
        got = 0
        for i in order:
            key, p = items[int(i)]
            diag_p = p.parent / "diagnostics.json"
            try:
                diag = json.loads(diag_p.read_text())
            except (OSError, ValueError):
                continue
            if int(diag.get("cluster_n_clusters") or 0) >= 3 and diag.get("cluster_burst_labels"):
                picked.append((key, p))
                got += 1
                if got >= per:
                    break
    return picked[:n_pick]


def build_separation_html(wells: list[dict], out_path: Path) -> Path:
    from plotly.offline import get_plotlyjs

    families = {n: FEATURE_FAMILY.get(n, "other") for w in wells for n in w["names"]}
    payload = json.dumps({"wells": wells, "family": families,
                          "familyColors": FAMILY_COLORS},
                         separators=(",", ":"), allow_nan=True).replace("NaN", "null")
    html = (_HTML_TEMPLATE
            .replace("/*__PLOTLY__*/", get_plotlyjs())
            .replace("/*__DATA__*/null", payload))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>UMAP Cluster Separation</title>
<style>
:root{--bg:#fafaf8;--panel:#fff;--ink:#1d1d1b;--muted:#6b6b66;--line:#e4e3de;
--a:#C2410C;--b:#1D4ED8;--burst:#e9b98f;--rest:#b9c4d0;--noise:#dddcd6;}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#17171a;--panel:#202024;
--ink:#ecebe6;--muted:#a09f99;--line:#34343a;--a:#FB923C;--b:#60A5FA;--burst:#6e4a2c;--rest:#3b4654;--noise:#2c2c31;}}
:root[data-theme="dark"]{--bg:#17171a;--panel:#202024;--ink:#ecebe6;--muted:#a09f99;
--line:#34343a;--a:#FB923C;--b:#60A5FA;--burst:#6e4a2c;--rest:#3b4654;--noise:#2c2c31;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{padding:18px 20px 6px}
h1{font-size:19px;margin:0 0 4px;font-weight:650}
.sub{color:var(--muted);font-size:13px;max-width:1100px}
.controls{display:flex;flex-wrap:wrap;gap:12px 18px;align-items:end;padding:12px 20px;
border-bottom:1px solid var(--line)}
.ctl{display:flex;flex-direction:column;gap:3px;font-size:12px;color:var(--muted)}
select{font:inherit;color:var(--ink);background:var(--panel);border:1px solid var(--line);
border-radius:6px;padding:5px 8px;min-width:150px;max-width:420px}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:6px;overflow:hidden}
.seg button{font:inherit;font-size:13px;border:0;background:var(--panel);color:var(--ink);
padding:5px 10px;cursor:pointer}
.seg button[aria-pressed="true"]{background:var(--ink);color:var(--bg)}
.swatch{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.verdict{padding:12px 20px 0;font-size:15px;max-width:1200px}
.verdict b{font-weight:650}
.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);gap:14px;padding:12px 20px 20px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:8px;min-width:0}
.card h2{font-size:13px;font-weight:600;margin:4px 6px 0;color:var(--muted)}
.key{font-size:12px;color:var(--muted);margin:2px 6px 0}
.wide{grid-column:1/-1}
.note{color:var(--muted);font-size:12px;padding:0 20px 24px;max-width:1100px}
@media (max-width:860px){.grid{grid-template-columns:1fr;padding:12px 16px}
.controls,header,.verdict,.note{padding-left:16px;padding-right:16px}select{min-width:0;max-width:100%}}
</style></head><body>
<header><h1>Which features separate two UMAP clusters?</h1>
<div class="sub">Clusters are the detector's HDBSCAN labels, fitted on a 5-D UMAP of the
background-z-normed bin features. Pick two groups; the bars rank every feature by how
strongly it differs between them. Click a bar to see that feature's distributions.
Click a point in the UMAP to set group A (Shift-click sets B).</div></header>
<div class="controls">
 <label class="ctl">Well<select id="well"></select></label>
 <label class="ctl"><span><span class="swatch" style="background:var(--a)"></span>Group A</span><select id="ga"></select></label>
 <label class="ctl"><span><span class="swatch" style="background:var(--b)"></span>Group B</span><select id="gb"></select></label>
 <div class="ctl">Rank by<div class="seg" id="metric">
  <button data-m="d" aria-pressed="true">Cohen's d</button>
  <button data-m="auc" aria-pressed="false">AUC</button>
  <button data-m="dz" aria-pressed="false">Δ background SD</button></div></div>
 <div class="ctl">Show<div class="seg" id="topk">
  <button data-k="12" aria-pressed="true">Top 12</button>
  <button data-k="99" aria-pressed="false">All 26</button></div></div>
</div>
<div class="verdict" id="verdict"></div>
<div class="grid">
 <div class="card"><h2>2-D UMAP of this well (display refit)</h2>
  <div class="key"><span class="swatch" style="background:var(--a)"></span>A
   <span class="swatch" style="background:var(--b);margin-left:10px"></span>B
   <span class="swatch" style="background:var(--burst);margin-left:10px"></span>other burst clusters
   <span class="swatch" style="background:var(--rest);margin-left:10px"></span>other rest clusters
   <span class="swatch" style="background:var(--noise);margin-left:10px"></span>noise</div>
  <div id="umap" style="height:430px"></div></div>
 <div class="card"><h2 id="barTitle">Feature separation</h2><div id="bars" style="height:450px"></div></div>
 <div class="card wide"><h2 id="distTitle">Distribution</h2><div id="dist" style="height:280px"></div></div>
</div>
<div class="note">Univariate, one feature at a time. <b>Cohen's d</b> and <b>Δ background SD</b>
are exact, computed from every bin in each group. |d| ≥ 0.8 is conventionally a large effect.
Δ is the mean difference in units of the well's resting-bin SD, which is the scale UMAP saw.
<b>AUC</b> = P(feature in A &gt; feature in B), where 0.5 = no separation and 1 or 0 = perfect.
AUC is exact for the burst/rest/noise unions and estimated from a cluster-stratified subsample
(40–150 bins per cluster) for individual clusters; it is marked "≈" when estimated.
Orange bars mean A is higher and blue bars mean B is higher. FF0 and FF1 are bit-identical
upstream. The UMAP is a ≤3000-bin display refit; its axes are per-well and not metric.</div>
<script>/*__PLOTLY__*/</script>
<script>
const DATA=/*__DATA__*/null;
const $=id=>document.getElementById(id);
const css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
let state={w:0,a:null,b:null,metric:"d",topk:12,feat:null};
const W=()=>DATA.wells[state.w];
const fmt=(x,p=2)=>x==null||!isFinite(x)?"–":Number(x).toFixed(p);
const cfg={displaylogo:false,responsive:true};
const cfgQuiet={displayModeBar:false,responsive:true};
function baseLayout(){return{paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",
 font:{color:css("--ink"),size:12},margin:{l:10,r:10,t:10,b:40}}}

// ---- groups -------------------------------------------------------------
function members(w,g){ // set of cluster labels in group g
 if(g==="BURST")return new Set(w.clusters.filter(c=>c.kind==="burst").map(c=>c.c));
 if(g==="REST")return new Set(w.clusters.filter(c=>c.kind==="rest").map(c=>c.c));
 if(g==="NOISE")return new Set([-1]);
 return new Set([+g.slice(1)])}
function groupList(w){const out=[];
 const n=k=>w.clusters.filter(c=>c.kind===k).reduce((s,c)=>s+c.n,0);
 const nc=k=>w.clusters.filter(c=>c.kind===k).length;
 if(nc("burst"))out.push(["BURST",`All burst clusters (${nc("burst")}) · n=${n("burst")}`]);
 if(nc("rest"))out.push(["REST",`All rest clusters (${nc("rest")}) · n=${n("rest")}`]);
 if(nc("noise"))out.push(["NOISE",`HDBSCAN noise · n=${n("noise")}`]);
 [...w.clusters].filter(c=>c.c>=0).sort((a,b)=>b.n-a.n)
  .forEach(c=>out.push(["C"+c.c,`Cluster ${c.c} · ${c.kind} · n=${c.n}`]));
 return out}
function label(w,g){const m=groupList(w).find(x=>x[0]===g);return m?m[1].split(" · n=")[0]:g}
function pooled(w,g){ // combine sufficient statistics (Chan et al. parallel variance)
 const S=members(w,g),cs=w.clusters.filter(c=>S.has(c.c)),F=w.names.length;
 const n=cs.reduce((s,c)=>s+c.n,0);
 const mean=Array(F).fill(0),raw=Array(F).fill(0),m2=Array(F).fill(0);
 cs.forEach(c=>{for(let j=0;j<F;j++){mean[j]+=c.n*c.mean[j]/n;raw[j]+=c.n*c.raw[j]/n}});
 cs.forEach(c=>{for(let j=0;j<F;j++){m2[j]+=c.m2[j]+c.n*(c.mean[j]-mean[j])**2}});
 return{n,mean,raw,m2}}
function aucOf(a,b){ // P(a>b)+0.5P(a=b), rank based
 if(!a.length||!b.length)return null;
 const all=a.map(v=>[v,0]).concat(b.map(v=>[v,1])).sort((p,q)=>p[0]-q[0]);
 let rsum=0,i=0;while(i<all.length){let j=i;while(j+1<all.length&&all[j+1][0]===all[i][0])j++;
  const r=(i+j)/2+1;for(let k=i;k<=j;k++)if(all[k][1]===0)rsum+=r;i=j+1}
 return(rsum-a.length*(a.length+1)/2)/(a.length*b.length)}
function sampleVals(w,g,j){const S=members(w,g),L=w.sample.label,z=w.sample.z[j],o=[];
 for(let i=0;i<L.length;i++)if(S.has(L[i]))o.push(z[i]);return o}
function compare(w,ga,gb){
 const A=pooled(w,ga),B=pooled(w,gb),F=w.names.length;
 const d=[],dz=[],auc=[];let exact=true;
 const ek=w.exact_auc[ga+"|"+gb],ekr=w.exact_auc[gb+"|"+ga];
 for(let j=0;j<F;j++){const s=Math.sqrt((A.m2[j]+B.m2[j])/Math.max(A.n+B.n-2,1));
  dz.push(A.mean[j]-B.mean[j]);d.push(s>1e-12?(A.mean[j]-B.mean[j])/s:null);
  if(ek)auc.push(ek[j]);else if(ekr)auc.push(ekr[j]==null?null:1-ekr[j]);
  else{exact=false;auc.push(aucOf(sampleVals(w,ga,j),sampleVals(w,gb,j)))}}
 return{A,B,d,dz,auc,exact}}
const strength=(m,v)=>v==null?-1:(m==="auc"?Math.abs(v-0.5):Math.abs(v));
function overlap(w,ga,gb){const a=members(w,ga);for(const c of members(w,gb))if(a.has(c))return true;return false}

// ---- UI -----------------------------------------------------------------
function populateWells(){$("well").innerHTML=DATA.wells.map((w,i)=>
 `<option value="${i}">${w.key} · ${w.clusters.filter(c=>c.c>=0).length} clusters</option>`).join("")}
function populateGroups(){const w=W(),gl=groupList(w),ids=gl.map(g=>g[0]);
 const opts=gl.map(g=>`<option value="${g[0]}">${g[1]}</option>`).join("");
 $("ga").innerHTML=opts;$("gb").innerHTML=opts;
 if(!ids.includes(state.a)||!ids.includes(state.b)||overlap(w,state.a,state.b)){
  if(ids.includes("BURST")&&ids.includes("REST")){state.a="BURST";state.b="REST"}
  else{const cs=ids.filter(x=>x[0]==="C");state.a=cs[0];state.b=cs[1]||ids[ids.length-1]}}
 $("ga").value=state.a;$("gb").value=state.b}
function drawUmap(){const w=W(),P=w.pts,A=members(w,state.a),B=members(w,state.b);
 const kind=new Map(w.clusters.map(c=>[c.c,c.kind]));
 const buckets={noise:[],rest:[],burst:[],A:[],B:[]};
 P.label.forEach((l,i)=>{if(A.has(l))buckets.A.push(i);else if(B.has(l))buckets.B.push(i);
  else buckets[kind.get(l)||"noise"].push(i)});
 const col={noise:css("--noise"),rest:css("--rest"),burst:css("--burst"),A:css("--a"),B:css("--b")};
 const name={noise:"noise",rest:"other rest",burst:"other burst",A:"A: "+label(w,state.a),B:"B: "+label(w,state.b)};
 const traces=["noise","rest","burst","B","A"].map(k=>({type:"scattergl",mode:"markers",name:name[k],
  x:buckets[k].map(i=>P.x[i]),y:buckets[k].map(i=>P.y[i]),customdata:buckets[k].map(i=>P.label[i]),
  hovertemplate:"cluster %{customdata}<extra>"+name[k]+"</extra>",
  marker:{size:k==="A"||k==="B"?5:4,color:col[k],opacity:k==="A"||k==="B"?0.9:0.55}}));
 Plotly.react("umap",traces,{...baseLayout(),showlegend:false,
  xaxis:{title:"UMAP-1",showticklabels:false,zeroline:false,gridcolor:css("--line")},
  yaxis:{title:"UMAP-2",showticklabels:false,zeroline:false,gridcolor:css("--line")},
  margin:{l:30,r:10,t:10,b:36}},cfg);
 const el=$("umap");el.removeAllListeners&&el.removeAllListeners("plotly_click");
 el.on("plotly_click",ev=>{const c=ev.points[0].customdata;if(c==null)return;
  const g=c<0?"NOISE":"C"+c;
  if(ev.event&&ev.event.shiftKey){if(overlap(w,state.a,g))return;state.b=g}
  else{if(overlap(w,g,state.b))return;state.a=g}
  $("ga").value=state.a;$("gb").value=state.b;state.feat=null;render()})}
function drawBars(){const w=W();
 if(overlap(w,state.a,state.b)){Plotly.purge("bars");Plotly.purge("dist");
  $("verdict").innerHTML="Groups A and B share clusters. Pick two non-overlapping groups.";return}
 const o=compare(w,state.a,state.b),m=state.metric,F=w.names.length;
 const idx=[...Array(F).keys()].sort((i,j)=>strength(m,o[m][j])-strength(m,o[m][i]));
 if(state.feat==null)state.feat=idx[0];
 const shown=idx.slice(0,Math.min(state.topk,F)).reverse();
 const ref=m==="auc"?0.5:0,vals=shown.map(j=>o[m][j]),ap=o.exact?"":"≈";
 const txt=shown.map(j=>m==="auc"?ap+fmt(o.auc[j],2):fmt(o[m][j],1));
 Plotly.react("bars",[{type:"bar",orientation:"h",y:shown.map(j=>w.names[j]),
  x:vals.map(v=>v==null?0:v-ref),base:ref,text:txt,textposition:"outside",cliponaxis:false,
  textfont:{size:11,color:css("--muted")},
  customdata:shown.map(j=>[fmt(o.d[j]),ap+fmt(o.auc[j],3),fmt(o.dz[j]),fmt(o.A.raw[j],3),fmt(o.B.raw[j],3),DATA.family[w.names[j]]]),
  marker:{color:vals.map(v=>v==null?css("--rest"):(v>=ref?css("--a"):css("--b"))),
   line:{width:shown.map(j=>j===state.feat?2:0),color:css("--ink")}},
  hovertemplate:"<b>%{y}</b> · %{customdata[5]}<br>Cohen's d %{customdata[0]}<br>AUC %{customdata[1]}"+
   "<br>Δ %{customdata[2]} background SD<br>raw mean A %{customdata[3]} · B %{customdata[4]}<extra></extra>"}],
  {...baseLayout(),margin:{l:150,r:44,t:10,b:44},bargap:0.25,
   xaxis:{title:{d:"Cohen's d  (A − B)",auc:"AUC  P(A > B)"+(o.exact?"":"  ≈ subsample"),dz:"Δ mean in background SD  (A − B)"}[m],
    zeroline:false,gridcolor:css("--line"),range:m==="auc"?[0,1.08]:undefined},
   yaxis:{tickfont:{size:11},automargin:true},
   shapes:[{type:"line",x0:ref,x1:ref,y0:-0.5,y1:shown.length-0.5,line:{color:css("--muted"),width:1}}]},cfgQuiet);
 const el=$("bars");el.removeAllListeners&&el.removeAllListeners("plotly_click");
 el.on("plotly_click",ev=>{state.feat=w.names.indexOf(ev.points[0].y);drawBars();drawDist()});
 $("barTitle").textContent=`Feature separation · A = ${label(w,state.a)} vs B = ${label(w,state.b)}`;
 const t=idx[0],t2=idx[1],dir=o.dz[t]>=0?"higher":"lower";
 const large=o.d.filter(v=>v!=null&&Math.abs(v)>=0.8).length;
 $("verdict").innerHTML=`Top separator: <b>${w.names[t]}</b> (${DATA.family[w.names[t]]}) is ${dir} in
  <span style="color:var(--a)">A</span> by <b>${fmt(Math.abs(o.dz[t]))} background SD</b>
  (Cohen's d ${fmt(o.d[t])}, AUC ${ap}${fmt(o.auc[t],3)}). Runner-up: ${w.names[t2]}
  (d ${fmt(o.d[t2])}). ${large} of ${F} features have |d| ≥ 0.8. n: A ${o.A.n}, B ${o.B.n} bins.`}
function drawDist(){const w=W(),j=state.feat;if(j==null||overlap(w,state.a,state.b))return;
 const za=sampleVals(w,state.a,j),zb=sampleVals(w,state.b,j);
 const mk=(v,g,col)=>({type:"violin",x:v,y0:label(w,g),name:label(w,g),orientation:"h",side:"both",
  line:{color:col},fillcolor:col,opacity:0.55,meanline:{visible:true},points:false,spanmode:"hard",hoverinfo:"x+name"});
 Plotly.react("dist",[mk(zb,state.b,css("--b")),mk(za,state.a,css("--a"))],
  {...baseLayout(),margin:{l:170,r:20,t:10,b:44},showlegend:false,
   xaxis:{title:`${w.names[j]} (background-z units)`,gridcolor:css("--line"),zeroline:true,zerolinecolor:css("--muted")},
   yaxis:{automargin:true}},cfgQuiet);
 $("distTitle").textContent=`Distribution of ${w.names[j]} · stratified subsample (A n=${za.length}, B n=${zb.length})`}
function render(){drawUmap();drawBars();drawDist()}
function bindSeg(id,key,attr,cast){$(id).querySelectorAll("button").forEach(b=>b.onclick=()=>{
 $(id).querySelectorAll("button").forEach(x=>x.setAttribute("aria-pressed","false"));
 b.setAttribute("aria-pressed","true");state[key]=cast(b.dataset[attr]);drawBars();drawDist()})}
populateWells();
$("well").onchange=e=>{state.w=+e.target.value;state.a=state.b=null;state.feat=null;populateGroups();render()};
$("ga").onchange=e=>{state.a=e.target.value;state.feat=null;render()};
$("gb").onchange=e=>{state.b=e.target.value;state.feat=null;render()};
bindSeg("metric","metric","m",String);bindSeg("topk","topk","k",Number);
populateGroups();render();
</script></body></html>
"""


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("importance", "separation"):
        s = sub.add_parser(name)
        s.add_argument("--config", type=Path, default=REPO / "pipeline_config_local.json")
        s.add_argument("--out-dir", type=Path, default=None,
                       help="Default: <analysis_root>/figures/umap_feature_importance")
    imp = sub.choices["importance"]
    imp.add_argument("--workers", type=int, default=12)
    imp.add_argument("--limit", type=int, default=None, help="First N wells (smoke test).")
    imp.add_argument("--recompute", action="store_true",
                     help="Ignore the cached per-well table.")
    sep = sub.choices["separation"]
    sep.add_argument("--wells", nargs="*", default=None,
                     help="Well keys 'recording_key/recNNNN/wellNNN' (substring match).")
    sep.add_argument("--n-auto", type=int, default=12,
                     help="Wells to auto-pick when --wells is not given.")
    sep.add_argument("--max-points", type=int, default=3000)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")

    analysis_root, ml_root = _resolve_roots(args.config)
    out_dir = args.out_dir or analysis_root / "figures" / "umap_feature_importance"
    out_dir.mkdir(parents=True, exist_ok=True)
    traces = _collect_traces(analysis_root, ml_root)
    logger.info("%d wells with a complete %s debug trace under %s", len(traces), ML_TASK, ml_root)

    if args.cmd == "importance":
        table = out_dir / "per_well_importance.parquet"
        if args.limit:
            traces = traces[: args.limit]
        if table.exists() and not args.recompute and not args.limit:
            df = pd.read_parquet(table)
        else:
            df = compute_importance(traces, args.workers)
            df.to_parquet(table if not args.limit else out_dir / "per_well_importance_smoke.parquet")
        summary = (df[df["level"] != "sanity"]
                   .groupby(["level", "unit", "family"])[["knn_importance", "eta2", "z_spread"]]
                   .median().sort_values("knn_importance", ascending=False))
        summary.to_csv(out_dir / "importance_summary_median.csv")
        for path in plot_importance(df, out_dir):
            logger.info("wrote %s", path)
        return 0

    if args.wells:
        chosen = [(k, pth) for k, pth in traces if any(w in k for w in args.wells)]
    else:
        chosen = _auto_pick(traces, args.n_auto)
    if not chosen:
        logger.error("no wells matched")
        return 1
    wells = []
    for key, pth in chosen:
        logger.info("separation: %s", key)
        try:
            wells.append(well_separation(key, pth, max_points=args.max_points))
        except (TypeError, ValueError) as exc:  # e.g. well never reached clustering
            logger.warning("skipping %s: %s", key, exc)
    out = build_separation_html(wells, out_dir / "umap_cluster_separation.html")
    logger.info("wrote %s (%.1f MB)", out, out.stat().st_size / 1e6)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
