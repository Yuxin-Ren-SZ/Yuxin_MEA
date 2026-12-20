"""Feature × feature Spearman correlation of the ML-burst bin features.

For every well with a debug trace, Spearman ρ is computed between all pairs of
the 26 bin features over that well's time bins (evenly subsampled to ≤5000
bins), on all bins and on rest (non-burst-cluster) bins. Per-well matrices are
pooled by median and IQR across wells. FF1 is dropped (bit-identical to FF0).

Outputs (default ``<analysis_root>/figures/umap_feature_importance/``):
``feature_correlation.png/.pdf/.svg`` (static, clustered), ``feature_correlation.html``
(interactive, hover shows median, IQR and n wells per pair) and
``feature_correlation_median.csv`` / ``feature_correlation_iqr.csv``.

    python scripts/feature_correlation_matrix.py --workers 16 [--recompute]

``--reduced R16`` re-pools the same per-well cache over the 16 features kept in R16
(``feature_reduction_experiment.DROP_STRICT``) and writes ``feature_correlation_R16.*``:
the reduced matrix, the strongest pairs that remain, and a full/R16/R13 comparison of
per-well collinearity (``feature_correlation_R16_summary.json``).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import feature_reduction_experiment as fre  # noqa: E402  (reduced feature sets)
import hmm_posterior_dependence as hpd  # noqa: E402  (dependency classes + colours)
import umap_feature_attribution as ufa  # noqa: E402  (loaders)

logger = logging.getLogger("feature_correlation_matrix")
MAX_BINS = 5000
REDUCED = {"full": [], "R16": fre.DROP_STRICT, "R13": fre.DROP_STRICT + fre.DROP_LOOSE}


def _spearman_matrix(X: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    R = np.column_stack([rankdata(X[:, j]) for j in range(X.shape[1])])
    sd = R.std(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(R, rowvar=False)
    C[sd == 0, :] = np.nan  # constant column: undefined, not 0
    C[:, sd == 0] = np.nan
    return C


def well_corr(well_key: str, path: str) -> dict | None:
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        trace = ufa._load_trace(Path(path))
        if trace.feature_matrix is None:
            return None
        X = np.asarray(trace.feature_matrix, dtype=float)
        names = list(trace.feature_names)
        keep = [j for j, n in enumerate(names) if n != "FF1"]
        X = X[:, keep]
        names = ["FF0≡FF1" if names[j] == "FF0" else names[j] for j in keep]
        labels = (np.full(len(X), -1) if trace.hdbscan_labels is None
                  else np.asarray(trace.hdbscan_labels, dtype=int))
        rest = ~np.isin(labels, list(ufa._burst_set(trace)))
        idx = np.unique(np.linspace(0, len(X) - 1, min(len(X), MAX_BINS)).astype(int))
        ridx = np.flatnonzero(rest)
        ridx = ridx[np.unique(np.linspace(0, len(ridx) - 1, min(len(ridx), MAX_BINS)).astype(int))]
        return {"well_key": well_key, "names": names,
                "all": _spearman_matrix(X[idx]).astype(np.float32),
                "rest": _spearman_matrix(X[ridx]).astype(np.float32)}


def compute(traces, workers: int) -> tuple[list[str], np.ndarray, np.ndarray, list[str]]:
    names, alls, rests, keys = None, [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(well_corr, k, str(p)): k for k, p in traces}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                r = fut.result()
            except Exception as exc:
                logger.warning("%s failed: %s", futs[fut], exc)
                continue
            if r is None:
                continue
            if names is None:
                names = r["names"]
            if r["names"] != names:
                logger.warning("%s: feature order differs, skipped", r["well_key"])
                continue
            alls.append(r["all"]); rests.append(r["rest"]); keys.append(r["well_key"])
            if i % 200 == 0 or i == len(futs):
                logger.info("correlation: %d/%d wells", i, len(futs))
    return names, np.stack(alls), np.stack(rests), keys


def _cluster_order(M: np.ndarray) -> list[int]:
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    D = 1.0 - np.abs(np.nan_to_num(M, nan=0.0))
    np.fill_diagonal(D, 0.0)
    D = (D + D.T) / 2
    return list(leaves_list(linkage(squareform(D, checks=False), method="average",
                                    optimal_ordering=True)))


def plot_static(names, med, iqr, med_rest, n_wells, by_sample, out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    from report.report_style import apply_style, caption, fc_div_cmap

    apply_style()
    order = _cluster_order(med)
    nm = [names[i] for i in order]
    cls = [hpd.CLASS_OF.get("FF0" if n == "FF0≡FF1" else n, "other") for n in nm]
    A = med[np.ix_(order, order)]
    Q = iqr[np.ix_(order, order)]
    R = med_rest[np.ix_(order, order)]
    # Lower triangle = all bins, upper triangle = rest bins only.
    tri = np.where(np.tril(np.ones_like(A, dtype=bool)), A, R)

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.75),
                             gridspec_kw={"width_ratios": [1, 1], "wspace": 0.42})
    cmap = fc_div_cmap()
    im = axes[0].imshow(tri, cmap=cmap, norm=TwoSlopeNorm(0, -1, 1), interpolation="nearest")
    n = len(nm)
    for i in range(n):
        for j in range(n):
            v = tri[i, j]
            if i != j and np.isfinite(v) and abs(v) >= 0.6:
                axes[0].text(j, i, f"{v:.1f}".replace("0.", ".").replace("-.", "−."),
                             ha="center", va="center", fontsize=3.4,
                             color="white" if abs(v) > 0.75 else "0.15")
    axes[0].plot([-0.5, n - 0.5], [-0.5, n - 0.5], color="0.3", lw=0.5)
    im2 = axes[1].imshow(np.where(np.eye(n, dtype=bool), np.nan, Q), cmap="Greys",
                         vmin=0, vmax=0.6, interpolation="nearest")
    for ax, title in ((axes[0], "a  Median Spearman ρ across wells"),
                      (axes[1], "b  Between-well spread (IQR of ρ)")):
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(nm, rotation=90, fontsize=4.6)
        ax.set_yticklabels(nm, fontsize=4.6)
        for lab, c in zip(ax.get_xticklabels(), cls):
            lab.set_color(hpd.CLASS_COLORS.get(c, "#333"))
        for lab, c in zip(ax.get_yticklabels(), cls):
            lab.set_color(hpd.CLASS_COLORS.get(c, "#333"))
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8, pad=14)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    axes[0].text(0, 1.012, "lower triangle: all bins · upper triangle: rest bins only",
                 transform=axes[0].transAxes, fontsize=5.5, color="0.35", va="bottom")
    cb = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=5)
    cb2 = fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.02)
    cb2.ax.tick_params(labelsize=5)
    handles = [plt.Line2D([0], [0], marker="s", ls="", color=c, label=k)
               for k, c in hpd.CLASS_COLORS.items()]
    fig.legend(handles=handles, loc="upper left", ncol=4, fontsize=6,
               bbox_to_anchor=(0.035, 0.985), title="Label colour = built from",
               title_fontsize=6, alignment="left")
    fig.suptitle("How the 25 bin features correlate with each other", x=0.04, ha="left",
                 fontsize=9.5, fontweight="bold", y=1.04)
    caption(fig, (
        f"Spearman rank correlation ρ between every pair of features, computed per well over "
        f"its time bins (≤{MAX_BINS} evenly spaced), then the median over {n_wells} wells "
        f"({', '.join(f'{s} n={v}' for s, v in sorted(by_sample.items()))}). Lower triangle: "
        "all bins; upper triangle: rest (non-burst-cluster) bins only; numbers shown where "
        "|ρ| ≥ 0.6. Rows are ordered by hierarchical clustering on 1 − |ρ| (all bins). "
        "Label colour = what the feature is built from (HMM posterior, HMM rates λ, "
        "HMM-free counts, spike times). (b) IQR of ρ across wells: dark = the pair's "
        "correlation varies a lot from well to well. FF1 omitted (bit-identical to FF0)."
    ), fontsize=5.6)
    paths = []
    for ext in ("png", "pdf", "svg"):
        p = out_dir / f"feature_correlation.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.12)
        paths.append(p)
    plt.close(fig)
    return paths


def _subset(names: list[str], drop: list[str]) -> list[int]:
    gone = set(drop) | {"FF1"}
    return [i for i, n in enumerate(names) if n.split("≡")[0] not in gone]


def well_spectrum(A: np.ndarray, idx: list[int]) -> dict[str, np.ndarray]:
    """Per-well collinearity of one feature subset, from each well's own ρ matrix.

    Each well's matrix is a true correlation matrix (PSD), unlike the median over wells,
    so the eigen-summaries are computed per well and pooled afterwards.
    """
    pr, cond, top, n09, n08 = [], [], [], [], []
    for w in A:
        M = w[np.ix_(idx, idx)].astype(float)
        ok = np.isfinite(M).all(axis=1)
        M = M[np.ix_(ok, ok)]
        ev = np.clip(np.linalg.eigvalsh(M), 0, None)
        pr.append(ev.sum() ** 2 / (ev ** 2).sum())
        cond.append(ev.max() / max(ev.min(), 1e-12))
        top.append(ev.max() / ev.sum())
        a = np.abs(M[np.triu_indices(len(M), 1)])
        n09.append(int((a >= 0.9).sum())); n08.append(int((a >= 0.8).sum()))
    return {"participation_ratio": np.array(pr), "condition_number": np.array(cond),
            "top_eig_share": np.array(top), "pairs_ge_0.9": np.array(n09),
            "pairs_ge_0.8": np.array(n08)}


def reduced_summary(names, A, Rr, keys) -> tuple[dict, pd.DataFrame]:
    med, med_rest = np.nanmedian(A, axis=0), np.nanmedian(Rr, axis=0)
    out = {"n_wells": len(keys), "sets": {}}
    for tag, drop in REDUCED.items():
        idx = _subset(names, drop)
        iu = np.triu_indices(len(idx), 1)
        m = np.abs(med[np.ix_(idx, idx)][iu]); r = np.abs(med_rest[np.ix_(idx, idx)][iu])
        spec = well_spectrum(A, idx)
        out["sets"][tag] = {
            "n_features": len(idx), "n_pairs": len(m),
            "median_pairs_ge_0.9": int((m >= 0.9).sum()),
            "median_pairs_ge_0.8": int((m >= 0.8).sum()),
            "median_pairs_ge_0.6": int((m >= 0.6).sum()),
            "rest_median_pairs_ge_0.8": int((r >= 0.8).sum()),
            "mean_abs_rho": round(float(m.mean()), 3),
            "max_abs_rho": round(float(m.max()), 3),
            "wells_with_no_pair_ge_0.9": round(float((spec["pairs_ge_0.9"] == 0).mean()), 3),
            **{f"{k}_q25_q50_q75": np.round(np.percentile(v, [25, 50, 75]), 3).tolist()
               for k, v in spec.items()},
        }
    # Strongest pairs left in R16, with their spread over wells.
    idx = _subset(names, REDUCED["R16"])
    rows = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            v = A[:, i, j]
            v = v[np.isfinite(v)]
            rows.append({"feature_a": names[i].split("≡")[0], "feature_b": names[j].split("≡")[0],
                         "median_rho": float(np.median(v)),
                         "rest_median_rho": float(np.nanmedian(Rr[:, i, j])),
                         "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
                         "frac_wells_abs_ge_0.9": float((np.abs(v) >= 0.9).mean()),
                         "in_loose_tier": bool({names[i], names[j]} & set(fre.DROP_LOOSE))})
    pairs = pd.DataFrame(rows)
    pairs = pairs.reindex(pairs["median_rho"].abs().sort_values(ascending=False).index)
    return out, pairs.reset_index(drop=True)


def plot_reduced(names, A, Rr, summary, pairs, by_sample, out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    from report.report_style import apply_style, caption, fc_div_cmap

    apply_style()
    idx = _subset(names, REDUCED["R16"])
    nm0 = [names[i].split("≡")[0] for i in idx]
    med = np.nanmedian(A, axis=0)[np.ix_(idx, idx)]
    med_rest = np.nanmedian(Rr, axis=0)[np.ix_(idx, idx)]
    order = _cluster_order(med)
    nm = [nm0[i] for i in order]
    cls = [hpd.CLASS_OF.get(n, "other") for n in nm]
    M, R = med[np.ix_(order, order)], med_rest[np.ix_(order, order)]
    tri = np.where(np.tril(np.ones_like(M, dtype=bool)), M, R)
    n = len(nm)

    fig = plt.figure(figsize=(8.0, 4.1))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], height_ratios=[1.25, 1],
                          wspace=0.95, hspace=0.75)
    ax = fig.add_subplot(gs[:, 0])
    im = ax.imshow(tri, cmap=fc_div_cmap(), norm=TwoSlopeNorm(0, -1, 1), interpolation="nearest")
    for i in range(n):
        for j in range(n):
            v = tri[i, j]
            if i != j and np.isfinite(v) and abs(v) >= 0.5:
                ax.text(j, i, f"{v:.2f}".replace("0.", ".").replace("-.", "−."),
                        ha="center", va="center", fontsize=3.6,
                        color="white" if abs(v) > 0.75 else "0.15")
    ax.plot([-0.5, n - 0.5], [-0.5, n - 0.5], color="0.3", lw=0.5)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(nm, rotation=90, fontsize=5.2); ax.set_yticklabels(nm, fontsize=5.2)
    for labs in (ax.get_xticklabels(), ax.get_yticklabels()):
        for lab, c in zip(labs, cls):
            lab.set_color(hpd.CLASS_COLORS.get(c, "#333"))
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("a  Median ρ, 16 kept features", loc="left", fontweight="bold",
                 fontsize=8, pad=14)
    ax.text(0, 1.012, "lower: all bins · upper: rest bins only", transform=ax.transAxes,
            fontsize=5.5, color="0.35", va="bottom")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=5)

    # b: strongest pairs left, with 10–90th percentile over wells.
    axb = fig.add_subplot(gs[0, 1])
    top = pairs.head(8).iloc[::-1]
    y = np.arange(len(top))
    col = ["#B4470F" if t else "#0072B2" for t in top["in_loose_tier"]]
    axb.hlines(y, top["p10"], top["p90"], color=col, lw=1.6, alpha=0.35)
    axb.scatter(top["median_rho"], y, color=col, s=14, zorder=3, label="all bins")
    axb.scatter(top["rest_median_rho"], y, facecolor="white", edgecolor=col, s=12, lw=0.8,
                zorder=3, label="rest bins")
    axb.axvline(0.9, color="0.4", lw=0.6, ls="--")
    axb.set_yticks(y)
    axb.set_yticklabels([f"{a} × {b}" for a, b in zip(top["feature_a"], top["feature_b"])],
                        fontsize=5.2)
    axb.set_xlim(0.4, 1.0)
    axb.set_xlabel("Spearman ρ (dot median, bar 10–90% of wells)", fontsize=5.6)
    axb.tick_params(labelsize=5.2)
    axb.set_title("b  Strongest pairs still in R16", loc="left", fontweight="bold", fontsize=8)
    axb.legend(fontsize=5, loc="upper left", frameon=False, handletextpad=0.2)

    # c: full vs R16 vs R13, collinearity summaries.
    axc = fig.add_subplot(gs[1, 1])
    sets = ["full", "R16", "R13"]
    lbl = {"full": "full (25)", "R16": "R16", "R13": "R13"}
    S = summary["sets"]
    metrics = [("pairs |ρ| ≥ 0.8\n(median matrix)", [S[s]["median_pairs_ge_0.8"] for s in sets]),
               ("pairs ≥ 0.8,\nrest bins", [S[s]["rest_median_pairs_ge_0.8"] for s in sets]),
               ("effective dims\n(per-well median)",
                [S[s]["participation_ratio_q25_q50_q75"][1] for s in sets])]
    w = 0.26
    colors = {"full": "#9AA5B1", "R16": "#0072B2", "R13": "#B4470F"}
    for k, s in enumerate(sets):
        xs = np.arange(len(metrics)) + (k - 1) * w
        vals = [m[1][k] for m in metrics]
        axc.bar(xs, vals, w * 0.92, color=colors[s], label=lbl[s])
        for x, v in zip(xs, vals):
            axc.text(x, v + 0.4, f"{v:.1f}" if isinstance(v, float) else f"{v}",
                     ha="center", va="bottom", fontsize=4.6)
    axc.set_xticks(np.arange(len(metrics)))
    axc.set_xticklabels([m[0] for m in metrics], fontsize=5.2)
    axc.tick_params(axis="y", labelsize=5)
    axc.set_ylim(0, max(max(m[1]) for m in metrics) * 1.22)
    axc.spines[["top", "right"]].set_visible(False)
    axc.legend(fontsize=5, frameon=False, ncol=3, loc="upper right",
               bbox_to_anchor=(1.0, 1.12), handlelength=1)
    axc.set_title("c  Duplicates gone, dimensions kept", loc="left", fontweight="bold",
                  fontsize=8, pad=10)

    fig.suptitle("After dropping the 10 duplicates, one strong pair is left", x=0.04,
                 ha="left", fontsize=9.5, fontweight="bold", y=1.0)
    f, r16, r13 = S["full"], S["R16"], S["R13"]
    caption(fig, (
        f"Same per-well Spearman matrices as the 25-feature figure (≤{MAX_BINS} bins per well, "
        f"{summary['n_wells']} wells: {', '.join(f'{s} n={v}' for s, v in sorted(by_sample.items()))}), "
        "restricted to the 16 features kept in R16 (FF1, participation, dParticipation_short/long, "
        "inv_isi_std, llr_hmm_std, dfr_unit_mean/std, post_mean, post_std dropped). Rest bins are "
        "those outside the production (26-feature) burst clusters. (a) Rows ordered by clustering "
        "on 1 − |ρ|; values shown where |ρ| ≥ 0.5; label colour = what the feature is built from, "
        "as in the 25-feature figure. (b) Orange = pair includes a looser-tier "
        "feature (dropped in R13). llr_hmm_q90 is 0.94 with llr_hmm_mean but only 0.84 with PFR, "
        "so it fails the strict every-pair ≥ 0.9 rule. (c) Effective dims = participation ratio "
        "(Σλ)²/Σλ² of each well's own ρ matrix, median over wells; per-well condition number "
        f"falls from {f['condition_number_q25_q50_q75'][1]:,.0f} to "
        f"{r16['condition_number_q25_q50_q75'][1]:,.0f} (R13 "
        f"{r13['condition_number_q25_q50_q75'][1]:,.0f})."
    ), fontsize=5.6)
    paths = []
    for ext in ("png", "pdf", "svg"):
        p = out_dir / f"feature_correlation_R16.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.12)
        paths.append(p)
    plt.close(fig)
    return paths


def plot_html(names, med, iqr, med_rest, iqr_rest, n_valid, n_wells, out_dir: Path,
              stem: str = "feature_correlation", label: str = "") -> Path:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    order = _cluster_order(med)
    nm = [names[i] for i in order]
    cls = [hpd.CLASS_OF.get("FF0" if n == "FF0≡FF1" else n, "other") for n in nm]
    ticks = [f'<span style="color:{hpd.CLASS_COLORS.get(c, "#333")}">{n}</span>'
             for n, c in zip(nm, cls)]
    o = np.ix_(order, order)

    def hover(M, Q, N):
        return [[f"{nm[i]} × {nm[j]}<br>median ρ = {M[i, j]:.2f}<br>IQR = {Q[i, j]:.2f}"
                 f"<br>wells = {int(N[i, j])}" for j in range(len(nm))] for i in range(len(nm))]

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.16,
                        subplot_titles=("All bins: median Spearman ρ",
                                        "Rest bins only: median Spearman ρ"))
    for col, (M, Q) in enumerate(((med[o], iqr[o]), (med_rest[o], iqr_rest[o])), start=1):
        fig.add_trace(go.Heatmap(
            z=np.round(M, 3), x=ticks, y=ticks, zmin=-1, zmax=1, zmid=0,
            colorscale="RdBu_r", text=hover(M, Q, n_valid[o]), hoverinfo="text",
            colorbar=dict(title="ρ", x=0.43 if col == 1 else 1.0, len=0.85),
            showscale=True), row=1, col=col)
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=10))
    fig.update_xaxes(tickangle=-60, tickfont=dict(size=10))
    fig.update_layout(
        title=dict(text=f"Bin-feature correlation (Spearman ρ){label}, median over {n_wells} wells",
                   x=0.01),
        height=760, width=1500, margin=dict(l=150, r=40, t=80, b=170),
        paper_bgcolor="#fafaf8", plot_bgcolor="#fafaf8")
    p = out_dir / f"{stem}.html"
    fig.write_html(p, include_plotlyjs=True, full_html=True)
    return p


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=REPO / "pipeline_config_local.json")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--reduced", choices=["R16"], default=None,
                   help="write the reduced-feature report instead of the 25-feature figure")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")

    analysis_root, ml_root = ufa._resolve_roots(args.config)
    out_dir = args.out_dir or analysis_root / "figures" / "umap_feature_importance"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "feature_correlation_per_well.npz"
    if cache.exists() and not args.recompute:
        z = np.load(cache, allow_pickle=False)
        names, A, Rr, keys = list(z["names"]), z["all"], z["rest"], list(z["keys"])
    else:
        traces = ufa._collect_traces(analysis_root, ml_root)
        names, A, Rr, keys = compute(traces, args.workers)
        np.savez_compressed(cache, names=np.array(names), all=A, rest=Rr, keys=np.array(keys))

    names = [str(n) for n in names]
    if args.reduced:
        by_sample = pd.Series([k.split("/")[0] for k in keys]).value_counts().to_dict()
        summary, pairs = reduced_summary(names, A, Rr, keys)
        (out_dir / "feature_correlation_R16_summary.json").write_text(json.dumps(summary, indent=1))
        pairs.round(4).to_csv(out_dir / "feature_correlation_R16_pairs.csv", index=False)
        for path in plot_reduced(names, A, Rr, summary, pairs, by_sample, out_dir):
            logger.info("wrote %s", path)
        idx = _subset(names, REDUCED["R16"])
        A, Rr = A[:, idx][:, :, idx], Rr[:, idx][:, :, idx]
        names = [names[i].split("≡")[0] for i in idx]
        med, med_rest = np.nanmedian(A, axis=0), np.nanmedian(Rr, axis=0)
        iqr = np.nanpercentile(A, 75, axis=0) - np.nanpercentile(A, 25, axis=0)
        iqr_rest = np.nanpercentile(Rr, 75, axis=0) - np.nanpercentile(Rr, 25, axis=0)
        pd.DataFrame(med, index=names, columns=names).round(4).to_csv(
            out_dir / "feature_correlation_R16_median.csv")
        pd.DataFrame(iqr, index=names, columns=names).round(4).to_csv(
            out_dir / "feature_correlation_R16_iqr.csv")
        logger.info("wrote %s", plot_html(names, med, iqr, med_rest, iqr_rest,
                                          np.isfinite(A).sum(axis=0), len(keys), out_dir,
                                          stem="feature_correlation_R16",
                                          label=", 16 features kept in R16"))
        for tag, s in summary["sets"].items():
            logger.info("%s: %s", tag, s)
        return 0

    med, med_rest = np.nanmedian(A, axis=0), np.nanmedian(Rr, axis=0)
    iqr = np.nanpercentile(A, 75, axis=0) - np.nanpercentile(A, 25, axis=0)
    iqr_rest = np.nanpercentile(Rr, 75, axis=0) - np.nanpercentile(Rr, 25, axis=0)
    n_valid = np.isfinite(A).sum(axis=0)
    by_sample = pd.Series([k.split("/")[0] for k in keys]).value_counts().to_dict()
    pd.DataFrame(med, index=names, columns=names).round(4).to_csv(out_dir / "feature_correlation_median.csv")
    pd.DataFrame(iqr, index=names, columns=names).round(4).to_csv(out_dir / "feature_correlation_iqr.csv")
    for path in plot_static(names, med, iqr, med_rest, len(keys), by_sample, out_dir):
        logger.info("wrote %s", path)
    logger.info("wrote %s", plot_html(names, med, iqr, med_rest, iqr_rest, n_valid, len(keys), out_dir))
    logger.info("pairs with undefined ρ in some wells: %d", int((n_valid < len(keys)).sum() // 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
