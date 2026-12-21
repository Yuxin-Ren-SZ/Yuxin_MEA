"""How much of the HMM posterior is re-expressed spike rate?

The ML burst detector fits a 2-state Poisson HMM to each unit's binned spike
counts; nothing else goes in. Its per-unit posteriors become five bin features
(``post_*``), its rates λ feed five more (``llr_hmm_*``, ``dfr_unit_*``) plus two
derivatives, and ``post_frac_gt_0_5`` also sets the z-norm background for every
feature, ranks the burst clusters and drives the burst gate. Several HMM-free
features (PFR, participation, Fano factor) summarise the same count matrix.

This script quantifies that overlap, per well, then pools:

* **unit level** — Spearman ρ between each fit unit's posterior and its own
  spike count, raw and Gaussian-smoothed (centred; forward–backward sees the
  future) at σ ∈ {0,1,2,4,8,16} bins, against the HMM's burst-state dwell time.
* **bin level** — Spearman ρ of ``post_mean`` / ``post_frac_gt_0_5`` with every
  other feature, over all bins and over rest (non-burst-cluster) bins only.
* **ladder** — ρ with ``post_mean`` for rate signals that add, in turn, the
  HMM's unit selection, per-unit normalisation by λ_bg, and temporal smoothing.

Checks per well: rebuilt counts reproduce the stored PFR column, and one unit's
posterior recomputed from its stored fit reproduces the stored row.

    python scripts/hmm_posterior_dependence.py --workers 16 [--limit 100] [--recompute]
"""
from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import umap_feature_attribution as ufa  # noqa: E402  (shared loaders + palette)

logger = logging.getLogger("hmm_posterior_dependence")

SIGMAS = (0, 1, 2, 4, 8, 16, 32, 64)  # bins
TARGETS = ("post_mean", "post_frac_gt_0_5")

# Dependency classes, from ml_burst_features.build_feature_matrix.
CLASS_OF = {
    **{f: "HMM posterior" for f in ("post_frac_gt_0_5", "post_mean", "post_std",
                                    "post_q90", "post_entropy")},
    **{f: "HMM λ (rates)" for f in ("llr_hmm_mean", "llr_hmm_std", "llr_hmm_q90",
                                   "dfr_unit_mean", "dfr_unit_std",
                                   "dLLR_short", "dLLR_long")},
    **{f: "Counts, HMM-free" for f in ("PFR", "participation", "FF0", "FF1", "FF2",
                                      "FF3", "dPFR_short", "dPFR_long",
                                      "dParticipation_short", "dParticipation_long")},
    **{f: "Spike times (ISI)" for f in ("inv_isi_mean", "inv_isi_std",
                                       "cv_isi_mean", "lv_mean")},
}
CLASS_COLORS = {
    "HMM posterior": "#0072B2",
    "HMM λ (rates)": "#56B4E9",
    "Counts, HMM-free": "#D55E00",
    "Spike times (ISI)": "#CC79A7",
}

# Feature × input dependency map (rows in build_feature_matrix order).
INPUTS = ["All-unit\ncounts", "Fit-unit\ncounts", "Spike\ntimes", "HMM\nλ",
          "HMM\npost.", "Fit-unit\nset"]
DEPENDS = {
    "post_frac_gt_0_5": [0, 1, 0, 1, 1, 1], "post_mean": [0, 1, 0, 1, 1, 1],
    "post_std": [0, 1, 0, 1, 1, 1], "post_q90": [0, 1, 0, 1, 1, 1],
    "post_entropy": [0, 1, 0, 1, 1, 1],
    "PFR": [1, 0, 0, 0, 0, 0], "participation": [1, 0, 0, 0, 0, 1],
    "FF0≡FF1": [1, 0, 0, 0, 0, 0], "FF2": [1, 0, 0, 0, 0, 0], "FF3": [1, 0, 0, 0, 0, 0],
    "llr_hmm_mean": [0, 1, 0, 1, 0, 1], "llr_hmm_std": [0, 1, 0, 1, 0, 1],
    "llr_hmm_q90": [0, 1, 0, 1, 0, 1],
    "inv_isi_mean": [0, 0, 1, 0, 0, 0], "inv_isi_std": [0, 0, 1, 0, 0, 0],
    "cv_isi_mean": [0, 0, 1, 0, 0, 0], "lv_mean": [0, 0, 1, 0, 0, 0],
    "dfr_unit_mean": [0, 1, 0, 1, 0, 1], "dfr_unit_std": [0, 1, 0, 1, 0, 1],
    "dPFR_short": [1, 0, 0, 0, 0, 0], "dPFR_long": [1, 0, 0, 0, 0, 0],
    "dParticipation_short": [1, 0, 0, 0, 0, 1], "dParticipation_long": [1, 0, 0, 0, 0, 1],
    "dLLR_short": [0, 1, 0, 1, 0, 1], "dLLR_long": [0, 1, 0, 1, 0, 1],
}

LADDER = [
    ("pfr_all", "PFR, all units"),
    ("pfr_fit", "PFR, HMM-fit units only"),
    ("pfr_fit_smooth", "… + temporal smoothing"),
    ("dfr_mean", "Per-unit ΔFR / λ_bg (fit units)"),
    ("dfr_mean_smooth", "… + temporal smoothing"),
]


# --------------------------------------------------------------------------- #
# Per-well computation
# --------------------------------------------------------------------------- #
def _rank(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(x)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    ra, rb = _rank(a), _rank(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def _fit_from_dict(d: dict):
    from yuxin_mea.analysis.ml_burst_hmm import UnitHMMFit

    keep = {k: v for k, v in d.items() if k in UnitHMMFit.__dataclass_fields__}
    fit = UnitHMMFit(**keep)
    if fit.transition is not None:
        fit.transition = np.asarray(fit.transition, dtype=float)
    if fit.start_prob is not None:
        fit.start_prob = np.asarray(fit.start_prob, dtype=float)
    return fit


def well_dependence(well_key: str, path: str) -> dict:
    from scipy.ndimage import gaussian_filter1d
    from threadpoolctl import threadpool_limits

    from yuxin_mea.analysis.burst_common import _compute_spike_matrix
    from yuxin_mea.analysis.ml_burst_hmm import posterior_burst

    out: dict = {"well_key": well_key, "sample": well_key.split("/")[0],
                 "status": "ok", "units": [], "bins": [], "ladder": []}
    with threadpool_limits(1):
        trace = ufa._load_trace(Path(path))
        if trace.feature_matrix is None or trace.posterior_matrix is None:
            out["status"] = "no_trace"
            return out
        st_raw = np.load(Path(path).parent / "debug_spike_times.npy", allow_pickle=True).item()
        st = {str(k): v for k, v in st_raw.items()}  # trace.unit_ids are strings
        units = list(trace.unit_ids)
        bins = np.asarray(trace.bins, dtype=float)
        n_bins = len(bins) - 1
        bin_size = float(trace.bin_size)
        S = _compute_spike_matrix(st, units, bins, n_bins).astype(float)
        X = np.asarray(trace.feature_matrix, dtype=float)
        names = list(trace.feature_names)
        P = np.asarray(trace.posterior_matrix, dtype=float)
        fits = [_fit_from_dict(d) for d in trace.hmm_fits]
        fit_rows = np.flatnonzero(~np.isnan(P).all(axis=1))

        # ---- checks: counts reproduce PFR; one posterior row reproduces ----
        pfr = S.sum(axis=0) / bin_size
        out["chk_pfr_maxabs"] = float(np.max(np.abs(pfr - X[:, names.index("PFR")])))
        if fit_rows.size:
            i0 = int(fit_rows[0])
            p0 = posterior_burst(S[i0], fits[i0], bin_size)
            out["chk_post_maxabs"] = float(np.nanmax(np.abs(p0 - P[i0])))
        else:
            out["chk_post_maxabs"] = float("nan")

        labels = (np.full(n_bins, -1) if trace.hdbscan_labels is None
                  else np.asarray(trace.hdbscan_labels, dtype=int))
        burst = np.isin(labels, list(ufa._burst_set(trace)))
        rest = ~burst
        out.update(n_bins=n_bins, n_units=len(units), n_fit=int(fit_rows.size),
                   bin_ms=bin_size * 1000.0, frac_burst_bins=float(burst.mean()))

        # ---- unit level -----------------------------------------------------
        for i in fit_rows:
            f = fits[int(i)]
            a11 = float(np.asarray(f.transition)[1, 1]) if f.transition is not None else np.nan
            row = {"unit": units[int(i)],
                   "dwell_bins": 1.0 / max(1e-9, 1.0 - a11) if np.isfinite(a11) else np.nan,
                   "rate_ratio": f.lambda_burst / max(f.lambda_bg, 1e-9)}
            for s in SIGMAS:
                c = S[i] if s == 0 else gaussian_filter1d(S[i], s, mode="nearest")
                row[f"rho_s{s}"] = _spearman(P[i], c)
                if s in (0, 4):
                    row[f"rho_rest_s{s}"] = _spearman(P[i][rest], c[rest])
            out["units"].append(row)

        # ---- bin level ------------------------------------------------------
        for t in TARGETS:
            y = X[:, names.index(t)]
            for j, n in enumerate(names):
                if n == t or n == "FF1":
                    continue
                out["bins"].append({
                    "target": t, "feature": "FF0≡FF1" if n == "FF0" else n,
                    "class": CLASS_OF.get(n, "other"),
                    "rho_all": _spearman(y, X[:, j]),
                    "rho_rest": _spearman(y[rest], X[rest, j]),
                })

        # ---- ladder ---------------------------------------------------------
        lam_bg = np.array([fits[int(i)].lambda_bg for i in fit_rows], dtype=float)
        dfr = (S[fit_rows] / bin_size - lam_bg[:, None]) / np.maximum(lam_bg, 1e-6)[:, None]
        rungs = {
            "pfr_all": S.sum(axis=0),
            "pfr_fit": S[fit_rows].sum(axis=0) if fit_rows.size else np.zeros(n_bins),
            "dfr_mean": dfr.mean(axis=0) if fit_rows.size else np.zeros(n_bins),
        }
        for t in TARGETS:
            y = X[:, names.index(t)]
            for key, sig in rungs.items():
                out["ladder"].append({"target": t, "rung": key, "sigma": 0,
                                      "rho_all": _spearman(y, sig),
                                      "rho_rest": _spearman(y[rest], sig[rest])})
            for key in ("pfr_fit", "dfr_mean"):
                best = (-np.inf, 0, np.nan)
                for s in SIGMAS[1:]:
                    sm = gaussian_filter1d(rungs[key], s, mode="nearest")
                    r = _spearman(y, sm)
                    if np.isfinite(r) and r > best[0]:
                        best = (r, s, _spearman(y[rest], sm[rest]))
                out["ladder"].append({"target": t, "rung": f"{key}_smooth",
                                      "sigma": best[1],
                                      "rho_all": best[0] if np.isfinite(best[0]) else np.nan,
                                      "rho_rest": best[2]})
    return out


def compute(traces: list[tuple[str, Path]], workers: int) -> dict[str, pd.DataFrame]:
    wells, units, bins_, ladder = [], [], [], []
    failed = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(well_dependence, k, str(p)): k for k, p in traces}
        for i, fut in enumerate(as_completed(futs), 1):
            key = futs[fut]
            try:
                r = fut.result()
            except Exception as exc:  # one bad trace must not kill the batch
                failed += 1
                logger.warning("%s failed: %s", key, exc)
                continue
            meta = {k: v for k, v in r.items() if k not in ("units", "bins", "ladder")}
            wells.append(meta)
            for rows, sink in ((r["units"], units), (r["bins"], bins_), (r["ladder"], ladder)):
                sink.extend({"well_key": key, "sample": r["sample"], **x} for x in rows)
            if i % 100 == 0 or i == len(futs):
                logger.info("dependence: %d/%d wells (%d failed)", i, len(futs), failed)
    return {"wells": pd.DataFrame(wells), "units": pd.DataFrame(units),
            "bins": pd.DataFrame(bins_), "ladder": pd.DataFrame(ladder)}


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def _iqr_row(ax, y, vals, color, *, marker="o", offset=0.0, filled=False):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    p10, p90 = np.percentile(v, [10, 90])
    ax.plot([p10, p90], [y + offset] * 2, color=color, lw=0.7, alpha=0.45)
    ax.plot([q1, q3], [y + offset] * 2, color=color, lw=3.0, alpha=0.85,
            solid_capstyle="butt")
    ax.plot(med, y + offset, marker, ms=3.6, mec=color, mew=1.0, zorder=3,
            mfc=color if filled else "white")


def plot(tables: dict[str, pd.DataFrame], out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from report.report_style import apply_style, caption

    apply_style()
    W, U, B, L = (tables[k] for k in ("wells", "units", "bins", "ladder"))
    ok = W[W["status"] == "ok"]
    n_wells = len(ok)

    fig = plt.figure(figsize=(7.4, 8.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.30)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.55)
    bot = outer[1].subgridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.55)
    ax_map, ax_unit = fig.add_subplot(top[0, 0]), fig.add_subplot(top[0, 1])
    ax_bin, ax_lad = fig.add_subplot(bot[0, 0]), fig.add_subplot(bot[0, 1])

    # ---- a: dependency map --------------------------------------------------
    feats = list(DEPENDS)
    M = np.array([DEPENDS[f] for f in feats], dtype=float)
    cls = [CLASS_OF.get("FF0" if f == "FF0≡FF1" else f, "other") for f in feats]
    rgb = np.ones((len(feats), len(INPUTS), 3))
    for r, c in enumerate(cls):
        col = np.array([int(CLASS_COLORS[c][k:k + 2], 16) / 255 for k in (1, 3, 5)])
        rgb[r, M[r] > 0] = col
    ax_map.imshow(rgb, aspect="auto", interpolation="nearest")
    ax_map.set_yticks(range(len(feats)))
    ax_map.set_yticklabels(feats, fontsize=5.6)
    for lab, c in zip(ax_map.get_yticklabels(), cls):
        lab.set_color(CLASS_COLORS[c])
    ax_map.set_xticks(range(len(INPUTS)))
    ax_map.set_xticklabels(INPUTS, fontsize=5.6)
    ax_map.xaxis.tick_top()
    ax_map.set_xticks(np.arange(-0.5, len(INPUTS)), minor=True)
    ax_map.set_yticks(np.arange(-0.5, len(feats)), minor=True)
    ax_map.grid(which="minor", color="white", lw=0.8)
    ax_map.tick_params(which="minor", length=0)
    for s in ax_map.spines.values():
        s.set_visible(False)
    ax_map.set_title("a  What each feature is built from", loc="left",
                     fontweight="bold", pad=26)

    # ---- b: unit level, ρ vs smoothing -------------------------------------
    med = [U[f"rho_s{s}"].median() for s in SIGMAS]
    q1 = [U[f"rho_s{s}"].quantile(0.25) for s in SIGMAS]
    q3 = [U[f"rho_s{s}"].quantile(0.75) for s in SIGMAS]
    xs = np.arange(len(SIGMAS))
    ax_unit.fill_between(xs, q1, q3, color="#0072B2", alpha=0.18, lw=0)
    ax_unit.plot(xs, med, "-o", color="#0072B2", ms=3.5, mfc="white",
                 label="all bins")
    medr = [U["rho_rest_s0"].median(), U["rho_rest_s4"].median()]
    ax_unit.plot([SIGMAS.index(0), SIGMAS.index(4)], medr, "s", color="#D55E00", ms=3.8, mfc="white",
                 label="rest bins only")
    ax_unit.set_xticks(xs)
    ax_unit.set_xticklabels([str(s) for s in SIGMAS])
    ax_unit.set_xlabel("Gaussian smoothing of the unit's counts, σ (bins)")
    ax_unit.set_ylabel("Spearman ρ(posterior, own count)")
    ax_unit.set_ylim(0, 1)
    ax_unit.grid(axis="y", lw=0.3, color="0.88")
    best_s = U[[f"rho_s{s}" for s in SIGMAS]].idxmax(axis=1).str.replace("rho_s", "").astype(float)
    ax_unit.legend(loc="lower right", fontsize=6)
    ax_unit.set_title("b  Unit level: posterior ≈ smoothed own rate", loc="left",
                      fontweight="bold")
    ax_unit.text(0.02, 0.97,
                 f"{len(U):,} fit units · median best σ = {best_s.median():.0f} bins\n"
                 f"median burst dwell 1/(1−a₁₁) = {U['dwell_bins'].median():.1f} bins",
                 transform=ax_unit.transAxes, va="top", fontsize=6, color="0.3")

    # ---- c: bin level, ρ(post_mean, feature) -------------------------------
    b = B[B["target"] == "post_mean"]
    order = (b.groupby("feature")["rho_all"].median().sort_values().index.tolist())
    for y, feat in enumerate(order):
        g = b[b["feature"] == feat]
        c = CLASS_COLORS.get(g["class"].iloc[0], "#808080")
        _iqr_row(ax_bin, y, g["rho_all"], c, offset=0.14)
        _iqr_row(ax_bin, y, g["rho_rest"], c, marker="s", offset=-0.14, filled=True)
    ax_bin.set_yticks(range(len(order)))
    ax_bin.set_yticklabels(order, fontsize=5.6)
    for lab, feat in zip(ax_bin.get_yticklabels(), order):
        lab.set_color(CLASS_COLORS.get(b[b["feature"] == feat]["class"].iloc[0], "#333"))
    ax_bin.axvline(0, color="0.6", lw=0.6)
    ax_bin.set_xlim(-1, 1)
    ax_bin.set_xlabel("Spearman ρ with post_mean (per well)")
    ax_bin.grid(axis="x", lw=0.3, color="0.88")
    ax_bin.set_title("c  Bin level: post_mean vs every feature", loc="left",
                     fontweight="bold")
    ax_bin.legend(handles=[
        Line2D([0], [0], marker="o", ls="", mfc="white", mec="0.3", label="all bins"),
        Line2D([0], [0], marker="s", ls="", mfc="0.3", mec="0.3", label="rest bins only")],
        loc="lower right", fontsize=6)

    # ---- d: ladder ----------------------------------------------------------
    for k, (rung, label) in enumerate(LADDER):
        for t, col, off in (("post_mean", "#0072B2", 0.14), ("post_frac_gt_0_5", "#D55E00", -0.14)):
            g = L[(L["target"] == t) & (L["rung"] == rung)]
            _iqr_row(ax_lad, len(LADDER) - 1 - k, g["rho_all"], col, offset=off)
    ax_lad.set_yticks(range(len(LADDER)))
    ax_lad.set_yticklabels([lab for _, lab in LADDER][::-1], fontsize=6)
    ax_lad.set_xlim(0, 1)
    ax_lad.set_xlabel("Spearman ρ with the posterior feature")
    ax_lad.grid(axis="x", lw=0.3, color="0.88")
    ax_lad.set_title("d  What gets a rate signal to the posterior", loc="left",
                     fontweight="bold")
    ax_lad.legend(handles=[
        Line2D([0], [0], color="#0072B2", lw=3, label="post_mean"),
        Line2D([0], [0], color="#D55E00", lw=3, label="post_frac_gt_0_5")],
        loc="lower left", fontsize=6)

    by_sample = ok.groupby("sample").size().to_dict()
    fig.suptitle("The HMM posterior is fit to spike counts only, and is largely a "
                 "temporally smoothed population rate", x=0.04, ha="left", fontsize=9.5,
                 fontweight="bold", y=0.995)
    caption(fig, (
        f"{n_wells} wells ({', '.join(f'{s} n={v}' for s, v in sorted(by_sample.items()))}); "
        "rows = IQR, whiskers = 10–90th percentile, marker = median across wells "
        "(units in b). (a) The 2-state Poisson HMM is fit to each unit's binned "
        "spike counts and nothing else; only units with ≥50 spikes and λ_burst/λ_bg "
        "≥ 1.5 are kept (the fit-unit set). Colour = dependency class. Beyond the "
        "five post_* features, post_frac_gt_0_5 also defines the z-norm background "
        "(bottom 50% of bins) for all 26 features, ranks HDBSCAN clusters to pick "
        "the burst set, and its event maximum is the burst gate (≥ 0.4), so posterior "
        "features have small background SD partly by construction. participation "
        "counts active units over all units but divides by the fit-unit count. "
        "(b) Spearman ρ between each fit unit's posterior and its own count, after "
        "centred Gaussian smoothing (forward–backward uses future bins). (c) "
        "Correlations within the HMM-λ class are partly mechanical (llr_hmm is "
        "affine in each unit's counts given λ). (d) Each rung adds one ingredient "
        "of the HMM; smoothed rungs report the best σ in {1,…,64} bins, which "
        "is slightly optimistic. FF1 omitted (bit-identical to FF0)."
    ))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "pdf", "svg"):
        p = out_dir / f"hmm_posterior_dependence.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.12)
        paths.append(p)
    plt.close(fig)
    return paths


def summarize(tables: dict[str, pd.DataFrame], out_dir: Path) -> Path:
    W, U, B, L = (tables[k] for k in ("wells", "units", "bins", "ladder"))
    lines = ["# HMM posterior dependence — summary", ""]
    ok = W[W["status"] == "ok"]
    lines.append(f"wells ok: {len(ok)}; no trace: {(W['status'] != 'ok').sum()}")
    lines.append(f"check PFR max|Δ| (worst well): {ok['chk_pfr_maxabs'].max():.3g}")
    lines.append(f"check posterior max|Δ| (worst well): {ok['chk_post_maxabs'].max():.3g}")
    lines.append(f"fit units: {len(U)}; median fit/total units per well: "
                 f"{(ok['n_fit'] / ok['n_units']).median():.2f}")
    lines.append("")
    lines.append("## unit level: median ρ(posterior, own count) by σ")
    for s in SIGMAS:
        lines.append(f"  σ={s:>2}: {U[f'rho_s{s}'].median():.3f}")
    lines.append(f"  rest bins σ=0: {U['rho_rest_s0'].median():.3f}; σ=4: {U['rho_rest_s4'].median():.3f}")
    lines.append(f"  median dwell bins: {U['dwell_bins'].median():.2f}")
    for t in TARGETS:
        b = B[B["target"] == t]
        n_nan = b.groupby("well_key")["rho_all"].apply(lambda s: s.isna().all()).sum()
        lines += ["", f"## bin level: median ρ({t}, feature)  [wells with all-NaN ρ: {n_nan}]"]
        tab = (b.groupby(["class", "feature"])[["rho_all", "rho_rest"]].median()
               .sort_values("rho_all", ascending=False))
        lines.append(tab.round(3).to_string())
        lines += ["", f"## ladder: median ρ with {t}"]
        lt = L[L["target"] == t].groupby("rung")[["rho_all", "rho_rest", "sigma"]].median()
        lines.append(lt.reindex([r for r, _ in LADDER]).round(3).to_string())
    p = out_dir / "hmm_posterior_dependence_summary.txt"
    p.write_text("\n".join(lines) + "\n")
    return p


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=REPO / "pipeline_config_local.json")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Default: <analysis_root>/figures/umap_feature_importance")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=None, help="Evenly spaced subset of N wells.")
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")

    analysis_root, ml_root = ufa._resolve_roots(args.config)
    out_dir = args.out_dir or analysis_root / "figures" / "umap_feature_importance"
    out_dir.mkdir(parents=True, exist_ok=True)
    traces = ufa._collect_traces(analysis_root, ml_root)
    tag = ""
    if args.limit:
        idx = np.linspace(0, len(traces) - 1, args.limit).astype(int)
        traces = [traces[i] for i in idx]
        tag = f"_n{args.limit}"
    cache = {k: out_dir / f"hmm_dep_{k}{tag}.parquet" for k in ("wells", "units", "bins", "ladder")}
    if all(c.exists() for c in cache.values()) and not args.recompute:
        tables = {k: pd.read_parquet(c) for k, c in cache.items()}
    else:
        tables = compute(traces, args.workers)
        for k, c in cache.items():
            tables[k].to_parquet(c)
    logger.info("wrote %s", summarize(tables, out_dir))
    for path in plot(tables, out_dir):
        logger.info("wrote %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
