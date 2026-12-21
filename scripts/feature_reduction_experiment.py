"""Does removing redundant bin features change the ML burst detector's output?

Runs the real detector (``compute_ml_bursts``: HMM → 26 features → 5-D UMAP →
HDBSCAN → temporal merge → posterior_peak gate) under several feature sets.
Only the matrix handed to ``cluster_bins`` is reduced: the ranking signal, gate,
and per-event descriptive columns still read the full matrix, so any change in
output comes from the clustering space alone.

Feature sets (redundancy from ``feature_correlation_matrix.py``, per-well
Spearman pooled over 1504 wells):

* ``full``       — all 26 (reference, UMAP seed 42 as in production)
* ``full_seed43``— all 26, UMAP seed 43: the noise floor for "any perturbation"
* ``R16``        — drop groups with every pair median |ρ| ≥ 0.9 (10 features)
* ``R13``        — also drop the 0.8–0.9 tier (3 more)

Two benches:

* **real** — a sample of production wells (debug spike times + their config),
  scored against the ``full`` refit: event-level F1 agreement, burst-time
  Jaccard, and the well-level burst metrics the report uses.
* **synthetic** — cascade cultures with known bursts (positive controls, easy →
  hard) and Poisson baselines (negative controls), scored against ground truth.

    python scripts/feature_reduction_experiment.py real --n-wells 150 --workers 16
    python scripts/feature_reduction_experiment.py synthetic --workers 16
    python scripts/feature_reduction_experiment.py report
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import umap_feature_attribution as ufa  # noqa: E402

logger = logging.getLogger("feature_reduction_experiment")

ALL_FEATURES = [
    "post_frac_gt_0_5", "post_mean", "post_std", "post_q90", "post_entropy",
    "PFR", "participation", "FF0", "FF1", "FF2", "FF3",
    "llr_hmm_mean", "llr_hmm_std", "llr_hmm_q90", "inv_isi_mean", "inv_isi_std",
    "cv_isi_mean", "lv_mean", "dfr_unit_mean", "dfr_unit_std",
    "dPFR_short", "dPFR_long", "dParticipation_short", "dParticipation_long",
    "dLLR_short", "dLLR_long",
]
# Strict tier: every pair in the group has median |ρ| ≥ 0.9 (all and rest bins).
DROP_STRICT = ["FF1", "participation", "dParticipation_short", "dParticipation_long",
               "inv_isi_std", "llr_hmm_std", "dfr_unit_mean", "dfr_unit_std",
               "post_mean", "post_std"]
# Looser tier: median |ρ| 0.8–0.9 with a kept member of the same group.
DROP_LOOSE = ["post_q90", "llr_hmm_q90", "dLLR_long"]

CONFIGS = {
    "full": {"drop": [], "seed": 42},
    "full_seed43": {"drop": [], "seed": 43},
    "R16": {"drop": DROP_STRICT, "seed": 42},
    "R13": {"drop": DROP_STRICT + DROP_LOOSE, "seed": 42},
}


# --------------------------------------------------------------------------- #
# Detector wrapper
# --------------------------------------------------------------------------- #
def run_detector(spike_times: dict, cfg, drop: list[str], cache: dict | None = None) -> dict:
    """compute_ml_bursts with ``drop`` removed from the clustering matrix only.

    ``cache`` holds the HMM fits/posteriors and the feature matrix, which do not
    depend on the feature set or the UMAP seed: the first run fills it, later runs
    (or a cache pre-filled from a stored debug trace) skip those slow stages.
    """
    from yuxin_mea.analysis import ml_burst_detector as det

    real_cluster_bins = det.cluster_bins
    real_fit, real_build = det.fit_all_units, det.build_feature_matrix
    cache = {} if cache is None else cache
    captured: dict = {}

    def _fit(*a, **kw):
        if "hmm" not in cache:
            cache["hmm"] = real_fit(*a, **kw)
        return cache["hmm"]

    def _build(*a, **kw):
        if "features" not in cache:
            cache["features"] = real_build(*a, **kw)
        return cache["features"]

    def _cluster_bins(X, feature_names, **kw):
        keep = [i for i, n in enumerate(feature_names) if n not in set(drop)]
        t0 = time.perf_counter()
        a = real_cluster_bins(X[:, keep], [feature_names[i] for i in keep], **kw)
        captured.update(cluster_s=time.perf_counter() - t0, labels=a.labels,
                        burst_labels=list(a.burst_labels), n_features=len(keep),
                        decision=a.decision)
        return a

    det.cluster_bins, det.fit_all_units, det.build_feature_matrix = _cluster_bins, _fit, _build
    t0 = time.perf_counter()
    try:
        res = det.compute_ml_bursts(spike_times, cfg)
    finally:
        det.cluster_bins, det.fit_all_units, det.build_feature_matrix = (
            real_cluster_bins, real_fit, real_build)
    total_s = time.perf_counter() - t0
    nb = res.network_bursts
    events = ([] if nb is None or len(nb) == 0
              else list(zip(nb["start"].astype(float), nb["end"].astype(float))))
    labels = captured.get("labels")
    return {
        "events": events,
        "total_s": total_s,
        "cluster_s": captured.get("cluster_s", np.nan),
        "n_features": captured.get("n_features", np.nan),
        "n_clusters": (int(len(set(labels[labels >= 0].tolist())))
                       if labels is not None else 0),
        "noise_frac": float((labels < 0).mean()) if labels is not None else np.nan,
        "n_burst_clusters": len(captured.get("burst_labels", [])),
        "clustered": labels is not None,
    }


def _config_from_debug(path: Path):
    from yuxin_mea.analysis.ml_burst_detector import MLBurstConfig

    raw = json.loads(path.read_text())
    fields = {f.name for f in dataclasses.fields(MLBurstConfig)}
    kw = {k: v for k, v in raw.items() if k in fields}
    if "ff_scale_multipliers" in kw:
        kw["ff_scale_multipliers"] = tuple(kw["ff_scale_multipliers"])
    return MLBurstConfig(**kw)


def _with_seed(cfg, seed: int):
    return dataclasses.replace(cfg, umap_random_state=int(seed))


# --------------------------------------------------------------------------- #
# Scoring helpers
# --------------------------------------------------------------------------- #
def _coverage_jaccard(a: list, b: list, duration: float, dt: float = 0.01) -> float:
    if not a and not b:
        return 1.0
    t = np.arange(0.0, duration, dt)
    def mask(ev):
        m = np.zeros(t.size, bool)
        for s, e in ev:
            m |= (t >= s) & (t < e)
        return m
    ma, mb = mask(a), mask(b)
    u = (ma | mb).sum()
    return float((ma & mb).sum() / u) if u else 1.0


def _well_metrics(events: list, duration: float) -> dict:
    n = len(events)
    dur = np.array([e - s for s, e in events]) if n else np.array([])
    starts = np.array(sorted(s for s, _ in events)) if n else np.array([])
    ibi = np.diff(starts) if n > 1 else np.array([])
    return {
        "nb_count": n,
        "nb_rate_per_min": 60.0 * n / max(duration, 1e-9),
        "nb_duration_mean": float(dur.mean()) if n else np.nan,
        "nb_ibi_cv": float(ibi.std() / ibi.mean()) if ibi.size > 1 and ibi.mean() > 0 else np.nan,
        "burst_time_frac": float(dur.sum() / max(duration, 1e-9)) if n else 0.0,
    }


def _agreement(events: list, ref: list) -> dict:
    from yuxin_mea.analysis.synthetic_validation import score_detection

    if not events and not ref:
        return {"agree_precision": 1.0, "agree_recall": 1.0, "agree_f1": 1.0}
    s = score_detection(events, ref)
    p = s["precision"] if np.isfinite(s["precision"]) else (1.0 if not events else 0.0)
    r = s["recall"] if np.isfinite(s["recall"]) else (1.0 if not ref else 0.0)
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"agree_precision": p, "agree_recall": r, "agree_f1": f1}


def _warmup() -> None:
    """Compile numba (UMAP / pynndescent) once per worker so the first timed
    clustering call is not charged ~9 s of JIT."""
    import warnings

    import hdbscan  # type: ignore
    import umap  # type: ignore

    warnings.filterwarnings("ignore")
    X = np.random.default_rng(0).normal(size=(400, 8))
    emb = umap.UMAP(n_components=5, n_neighbors=30, min_dist=0.0, random_state=42).fit_transform(X)
    hdbscan.HDBSCAN(min_cluster_size=30, min_samples=5).fit(emb)


# --------------------------------------------------------------------------- #
# Real-well bench
# --------------------------------------------------------------------------- #
def real_well(well_key: str, path: str) -> list[dict]:
    from threadpoolctl import threadpool_limits

    d = Path(path).parent
    with threadpool_limits(1):
        st_raw = np.load(d / "debug_spike_times.npy", allow_pickle=True).item()
        st = {str(k): np.asarray(v, float) for k, v in st_raw.items()}
        cfg = _config_from_debug(d / "debug_config.json")
        duration = max((float(v.max()) for v in st.values() if v.size), default=0.0)
        stored = pd.read_pickle(d / "network_bursts.pkl")
        n_stored = 0 if stored is None else len(stored)
        # Pre-fill the slow stages from the stored trace (HMM ≈ minutes per well).
        trace = ufa._load_trace(Path(path))
        from hmm_posterior_dependence import _fit_from_dict
        cache = {"hmm": ([_fit_from_dict(x) for x in trace.hmm_fits],
                         np.asarray(trace.posterior_matrix, float)),
                 "features": (np.asarray(trace.feature_matrix, float), list(trace.feature_names))}
        out, ref = [], None
        for name, spec in CONFIGS.items():
            r = run_detector(st, _with_seed(cfg, spec["seed"]), spec["drop"], cache)
            if name == "full":
                ref = r["events"]
            row = {"well_key": well_key, "sample": well_key.split("/")[0], "config": name,
                   "duration_s": duration, "n_stored": n_stored,
                   **{k: v for k, v in r.items() if k != "events"},
                   **_well_metrics(r["events"], duration),
                   **_agreement(r["events"], ref),
                   "coverage_jaccard": _coverage_jaccard(r["events"], ref, duration)}
            out.append(row)
        return out


def bench_real(traces, n_wells: int, workers: int, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    by_sample: dict[str, list] = {}
    for k, p in traces:
        by_sample.setdefault(k.split("/")[0], []).append((k, p))
    per = int(np.ceil(n_wells / len(by_sample)))
    chosen = []
    for s in sorted(by_sample):
        items = by_sample[s]
        chosen += [items[int(i)] for i in rng.choice(len(items), min(per, len(items)), replace=False)]
    rows, failed = [], 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_warmup) as ex:
        futs = {ex.submit(real_well, k, str(p)): k for k, p in chosen}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                rows.extend(fut.result())
            except Exception as exc:
                failed += 1
                logger.warning("%s failed: %s", futs[fut], exc)
            if i % 10 == 0 or i == len(futs):
                logger.info("real: %d/%d wells (%d failed)", i, len(futs), failed)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Synthetic bench
# --------------------------------------------------------------------------- #
SYNTH_GRID = [
    # name, recruitment, burst_rate_hz, baseline_rate_hz
    ("easy", 0.8, 50.0, 0.5),
    ("mid_recruit", 0.4, 30.0, 0.5),
    ("weak_rate", 0.6, 12.0, 1.0),
    ("hard", 0.3, 10.0, 2.0),
]


def synth_case(case: str, seed: int) -> list[dict]:
    from threadpoolctl import threadpool_limits

    from yuxin_mea.analysis.ml_burst_detector import MLBurstConfig
    from yuxin_mea.analysis.synthetic_validation import (
        generate_cascade_culture, generate_poisson_baseline, score_detection)

    duration, n_units = 300.0, 60
    with threadpool_limits(1):
        if case == "poisson":
            ds = generate_poisson_baseline(n_units, duration, rate_hz=1.5, seed=seed)
        else:
            _, rec, brate, base = next(g for g in SYNTH_GRID if g[0] == case)
            rng = np.random.default_rng(1000 + seed)
            # Irregular inter-burst intervals (3–15 s), 0.3–0.8 s long bursts.
            centers, t = [], 4.0
            while t < duration - 4.0:
                centers.append(t)
                t += float(rng.uniform(3.0, 15.0))
            ds = generate_cascade_culture(n_units, duration, centers,
                                          burst_duration_s=float(rng.uniform(0.3, 0.8)),
                                          burst_rate_hz=brate, baseline_rate_hz=base,
                                          recruitment=rec, seed=seed)
        st = {k: np.asarray(v, float) for k, v in ds.spike_times.items()}
        cfg = MLBurstConfig(cluster_embedding_mode="umap", umap_n_components=5,
                            umap_n_neighbors=30, umap_min_dist=0.0)
        out, cache = [], {}
        for name, spec in CONFIGS.items():
            try:
                r = run_detector(st, _with_seed(cfg, spec["seed"]), spec["drop"], cache)
            except Exception as exc:  # e.g. too few fit units on a Poisson baseline
                r = {"events": [], "total_s": np.nan, "cluster_s": np.nan,
                     "n_features": np.nan, "n_clusters": 0, "noise_frac": np.nan,
                     "n_burst_clusters": 0, "clustered": False, "error": str(exc)[:80]}
            sc = score_detection(r["events"], ds.burst_intervals)
            out.append({"case": case, "seed": seed, "config": name,
                        "n_true": len(ds.burst_intervals), "n_detected": len(r["events"]),
                        **{k: sc[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")},
                        **{k: v for k, v in r.items() if k != "events"}})
        return out


def bench_synth(workers: int, seeds=range(6)) -> pd.DataFrame:
    cases = [c for c, *_ in SYNTH_GRID] + ["poisson"]
    jobs = [(c, s) for c in cases for s in seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_warmup) as ex:
        futs = {ex.submit(synth_case, c, s): (c, s) for c, s in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                rows.extend(fut.result())
            except Exception as exc:
                logger.warning("%s failed: %s", futs[fut], exc)
            if i % 6 == 0 or i == len(futs):
                logger.info("synthetic: %d/%d", i, len(futs))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def summarize(real: pd.DataFrame, synth: pd.DataFrame, out_dir: Path) -> dict:
    s: dict = {}
    full = real[real["config"] == "full"].set_index("well_key")
    s["n_wells"] = int(full.shape[0])
    s["full_matches_stored_frac"] = float((full["nb_count"] == full["n_stored"]).mean())
    by = {}
    for name in CONFIGS:
        g = real[real["config"] == name].set_index("well_key").reindex(full.index)
        both = full["nb_count"] + g["nb_count"] > 0
        by[name] = {
            "n_features": float(g["n_features"].median()),
            "agree_f1_median": float(g.loc[both, "agree_f1"].median()),
            "agree_f1_mean": float(g.loc[both, "agree_f1"].mean()),
            "agree_f1_ge_0.9_frac": float((g.loc[both, "agree_f1"] >= 0.9).mean()),
            "coverage_jaccard_median": float(g.loc[both, "coverage_jaccard"].median()),
            "same_count_frac": float((g["nb_count"] == full["nb_count"]).mean()),
            "nb_count_median": float(g["nb_count"].median()),
            "nb_rate_spearman_vs_full": float(g["nb_rate_per_min"].corr(full["nb_rate_per_min"], method="spearman")),
            "nb_duration_spearman_vs_full": float(g["nb_duration_mean"].corr(full["nb_duration_mean"], method="spearman")),
            "nb_count_abs_diff_median": float((g["nb_count"] - full["nb_count"]).abs().median()),
            "zero_vs_nonzero_flips": int(((g["nb_count"] == 0) != (full["nb_count"] == 0)).sum()),
            "n_clusters_median": float(g["n_clusters"].median()),
            "noise_frac_median": float(g["noise_frac"].median()),
            "cluster_s_median": float(g["cluster_s"].median()),
            "total_s_median": float(g["total_s"].median()),
        }
    s["real"] = by
    syn = {}
    for (case, name), g in synth.groupby(["case", "config"]):
        syn.setdefault(case, {})[name] = {
            "f1_mean": float(g["f1"].mean()), "precision_mean": float(g["precision"].mean()),
            "recall_mean": float(g["recall"].mean()), "fp_mean": float(g["fp"].mean()),
            "n_detected_mean": float(g["n_detected"].mean()), "n_true_mean": float(g["n_true"].mean()),
            "n": int(len(g)),
        }
    s["synthetic"] = syn
    (out_dir / "feature_reduction_summary.json").write_text(json.dumps(s, indent=2))
    return s


def plot(real: pd.DataFrame, synth: pd.DataFrame, s: dict, out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    from report.report_style import apply_style, caption

    apply_style()
    names = list(CONFIGS)
    labels = {"full": "Full 26", "full_seed43": "Seed 43", "R16": "R16", "R13": "R13"}
    long = {"full": "Full 26 (reference)", "full_seed43": "Full 26, UMAP seed 43",
            "R16": "Reduced 16", "R13": "Reduced 13"}
    colors = {"full": "#3A3A3A", "full_seed43": "#9A9A9A", "R16": "#0072B2", "R13": "#D55E00"}
    full = real[real["config"] == "full"].set_index("well_key")

    fig = plt.figure(figsize=(7.4, 5.6))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.42)
    ax_f1, ax_rate, ax_time = (fig.add_subplot(gs[0, i]) for i in range(3))
    ax_syn = fig.add_subplot(gs[1, :])

    # a: agreement with the full run, per well
    cmp_names = ["full_seed43", "R16", "R13"]
    data = []
    for n in cmp_names:
        g = real[real["config"] == n].set_index("well_key").reindex(full.index)
        both = full["nb_count"] + g["nb_count"] > 0
        data.append(g.loc[both, "agree_f1"].dropna().values)
    bp = ax_f1.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                       medianprops=dict(color="white", lw=1.4))
    for patch, n in zip(bp["boxes"], cmp_names):
        patch.set_facecolor(colors[n]); patch.set_edgecolor(colors[n])
    for k, (n, v) in enumerate(zip(cmp_names, data), start=1):
        x = np.random.default_rng(k).normal(k, 0.06, v.size)
        ax_f1.scatter(x, v, s=2.5, color=colors[n], alpha=0.35, lw=0, zorder=3)
    ax_f1.set_xticks(range(1, 4)); ax_f1.set_xticklabels([labels[n] for n in cmp_names], fontsize=6)
    ax_f1.set_ylabel("Event F1 vs full run"); ax_f1.set_ylim(0, 1.05)
    ax_f1.set_title("a  Same bursts as the full run?", loc="left", fontweight="bold", fontsize=8)

    # b: burst rate, reduced vs full
    for n, mk in (("R16", "o"), ("R13", "s")):
        g = real[real["config"] == n].set_index("well_key").reindex(full.index)
        ax_rate.scatter(full["nb_rate_per_min"], g["nb_rate_per_min"], s=6, marker=mk,
                        facecolor="none", edgecolor=colors[n], lw=0.6, label=long[n])
    lim = max(full["nb_rate_per_min"].max(), 1) * 1.05
    ax_rate.plot([0, lim], [0, lim], color="0.6", lw=0.6)
    ax_rate.set_xlim(0, lim); ax_rate.set_ylim(0, lim)
    ax_rate.set_xlabel("Bursts / min, full"); ax_rate.set_ylabel("Bursts / min, reduced")
    ax_rate.legend(fontsize=5.5, loc="upper left")
    ax_rate.set_title("b  Well-level burst rate", loc="left", fontweight="bold", fontsize=8)

    # c: clustering time
    med = [real[real["config"] == n]["cluster_s"].median() for n in names]
    ax_time.bar(range(len(names)), med, color=[colors[n] for n in names], width=0.65)
    ax_time.set_xticks(range(len(names))); ax_time.set_xticklabels([labels[n] for n in names], fontsize=5.5)
    ax_time.set_ylabel("Clustering time (s, median)")
    ax_time.set_title("c  Clustering cost", loc="left", fontweight="bold", fontsize=8)

    # d: synthetic F1 vs ground truth
    cases = [c for c, *_ in SYNTH_GRID]
    w = 0.2
    for j, n in enumerate(names):
        vals = [synth[(synth["case"] == c) & (synth["config"] == n)]["f1"] for c in cases]
        means = [v.mean() for v in vals]
        sds = [v.std() for v in vals]
        x = np.arange(len(cases)) + (j - 1.5) * w
        ax_syn.bar(x, means, w * 0.92, yerr=sds, color=colors[n], label=long[n],
                   error_kw=dict(lw=0.6, capsize=1.5))
    fp = synth[synth["case"] == "poisson"].groupby("config")["n_detected"].mean()
    case_lab = {"easy": "Easy\n80% recruited, 50 Hz", "mid_recruit": "Mid\n40% recruited, 30 Hz",
                "weak_rate": "Weak rate\n60%, 12 Hz, 1 Hz bg", "hard": "Hard\n30%, 10 Hz, 2 Hz bg"}
    ax_syn.set_xticks(range(len(cases))); ax_syn.set_xticklabels([case_lab[c] for c in cases], fontsize=6)
    ax_syn.set_ylabel("F1 vs ground truth"); ax_syn.set_ylim(0, 1.3)
    ax_syn.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_syn.legend(ncol=4, fontsize=6, loc="upper center", frameon=False)
    ax_syn.text(cases.index("hard"), 0.06, "missed by every\nconfiguration", ha="center",
                fontsize=6, color="0.3")
    ax_syn.set_title("d  Synthetic cultures with known bursts (6 seeds each)", loc="left",
                     fontweight="bold", fontsize=8)
    ax_syn.text(0.0, -0.32, "Negative control (Poisson, no bursts), false bursts per 5-min recording: "
                + " · ".join(f"{labels[n]} {fp.get(n, np.nan):.1f}" for n in names),
                transform=ax_syn.transAxes, fontsize=6, color="0.3")

    r = s["real"]
    fig.suptitle("Dropping the 10 strict duplicates changes burst calls only slightly",
                 x=0.04, ha="left", fontsize=9.5, fontweight="bold", y=1.0)
    caption(fig, (
        f"Real detector (HMM → features → 5-D UMAP → HDBSCAN → merge → gate) re-run on "
        f"{s['n_wells']} production wells sampled across CX118/CX138/CX169; only the matrix "
        "given to clustering is reduced. Reduced 16 drops 10 features whose group has every "
        "pair at median |ρ| ≥ 0.9; Reduced 13 also drops post_q90, llr_hmm_q90, dLLR_long "
        "(0.8–0.9). Full 26 with UMAP seed 43 is the noise floor: what any harmless "
        "perturbation does. (a) Event-level F1 against the full run, wells where either run "
        "found bursts; mean F1 (share of wells ≥ 0.9): seed 43 "
        f"{r['full_seed43']['agree_f1_mean']:.3f} ({r['full_seed43']['agree_f1_ge_0.9_frac']:.0%}), "
        f"R16 {r['R16']['agree_f1_mean']:.3f} ({r['R16']['agree_f1_ge_0.9_frac']:.0%}), "
        f"R13 {r['R13']['agree_f1_mean']:.3f} ({r['R13']['agree_f1_ge_0.9_frac']:.0%}). (b) Bursts per minute per well. (c) Median "
        "time of the UMAP + HDBSCAN step. (d) Synthetic cascade cultures (60 units, 300 s, "
        "irregular bursts) scored against ground truth; bars = mean ± SD over 6 seeds."
    ), fontsize=5.8)
    paths = []
    for ext in ("png", "pdf", "svg"):
        p = out_dir / f"feature_reduction.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.12)
        paths.append(p)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["real", "synthetic", "report"])
    p.add_argument("--config", type=Path, default=REPO / "pipeline_config_local.json")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--n-wells", type=int, default=150)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")

    analysis_root, ml_root = ufa._resolve_roots(args.config)
    out_dir = args.out_dir or analysis_root / "figures" / "umap_feature_importance"
    out_dir.mkdir(parents=True, exist_ok=True)
    real_p, syn_p = out_dir / "feature_reduction_real.parquet", out_dir / "feature_reduction_synth.parquet"
    if args.cmd == "real":
        traces = [(k, pth) for k, pth in ufa._collect_traces(analysis_root, ml_root)
                  if (pth.parent / "debug_spike_times.npy").exists()]
        bench_real(traces, args.n_wells, args.workers).to_parquet(real_p)
    elif args.cmd == "synthetic":
        bench_synth(args.workers).to_parquet(syn_p)
    else:
        real, synth = pd.read_parquet(real_p), pd.read_parquet(syn_p)
        # Real bursts but nothing detected: precision is undefined, F1 is 0.
        miss = synth["f1"].isna() & (synth["n_true"] > 0)
        synth.loc[miss, ["f1", "recall"]] = 0.0
        s = summarize(real, synth, out_dir)
        print(json.dumps(s, indent=1))
        for path in plot(real, synth, s, out_dir):
            logger.info("wrote %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
