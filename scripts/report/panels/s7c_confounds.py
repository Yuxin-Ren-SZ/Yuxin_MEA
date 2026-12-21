"""S7c — what the migration measurement is conditional on, and what shakes it."""
from __future__ import annotations

from ..panel_base import panel_main

NAME = "S7c_migration_confounds"
FIGSIZE = (7.0, 5.0)
CAPTION = (
    "Conditions and sensitivities for the resting-centroid migration analysis. "
    "(a) Fraction of recordings with a usable detector trace, by arm and treatment-day "
    "bin. The detector needs at least 15 sortable units and IVH removes units, so "
    "availability is itself an outcome: baseline coverage is even across arms (94%) but "
    "post-treatment coverage is not (Control 91%, IVH_Late 75%, IVH_Early 58%), and it "
    "decays with treatment day — at the τ+14 endpoint IVH_Early rests on 4 wells "
    "against Control's 19. Every number in Figure S7 is conditional on the well still "
    "having sortable units, a selection that cannot be removed, only stated, and the "
    "late bins are too thin to read as a time course. "
    "(b) Well-level drift response at the endpoint against that well's change in unit "
    "count. Neither projection tracks unit loss (Spearman rho = −0.04 and +0.03, both "
    "p > 0.8), so the displacement is not unit loss in disguise. "
    "(c) The same difference-in-differences computed raw and after residualising on "
    "unit change; the two are nearly identical, as (b) implies. Unit count lies on the "
    "causal path from treatment to drift, so the raw estimate is the primary one and "
    "the adjusted estimate answers only the narrower question. "
    "(d) Difference-in-differences recomputed with the four lowest-variance derivative "
    "features removed from the feature space. The burstward projection keeps its sign "
    "and its size (IVH_Late −1.24 to −0.88, IVH_Early −3.42 to −3.09); the orthogonal "
    "projection keeps its sign but swings by several standard deviations (IVH_Late "
    "+1.31 to +2.16, IVH_Early +7.28 to +9.26) and is not significant under either "
    "choice, so the burstward axis carries the robust signal and the orthogonal one "
    "is reported as imprecise."
)


def make_fig(ctx):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr

    from .. import migration as M
    from .. import panel_data as D
    from .. import report_style as RS
    from .. import stats as S

    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE)
    ep = M.endpoint(ctx)
    out_rows: list[dict] = []

    # -- (a) coverage ------------------------------------------------------- #
    ax = axes[0, 0]
    cov = M.coverage(ctx)
    arms = [a for a in D.MAIN_ARMS if a in set(cov.arm)]
    bins = sorted(cov.tauc.unique())
    grid = np.full((len(arms), len(bins)), np.nan)
    for i, a in enumerate(arms):
        for j, t in enumerate(bins):
            sub = cov[(cov.arm == a) & (cov.tauc == t)]
            if len(sub):
                grid[i, j] = float(sub.frac_usable.iloc[0])
    im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels(["pre" if t < 0 else f"{t:g}" for t in bins], fontsize=6)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([RS.metric_label(a) if False else a for a in arms], fontsize=6.5)
    ax.set_xlabel("treatment day (bin centre)", fontsize=7)
    for i in range(len(arms)):
        for j in range(len(bins)):
            if np.isfinite(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center",
                        fontsize=5, color="0.15")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02).set_label(
        "usable fraction", fontsize=6)
    ax.set_title("a  Trace availability is an outcome", loc="left",
                 fontweight="bold", fontsize=8, color=RS.INK)
    for _, r in cov.iterrows():
        out_rows.append(dict(panel="coverage", arm=r.arm, tauc=r.tauc,
                             value=r.frac_usable, n=r.n_recordings))

    # -- (b) drift vs unit change ------------------------------------------- #
    ax = axes[0, 1]
    resp = M.response(ctx)
    tw = M.tidy_with_drift(ctx)
    units = S.well_response_by_tau(tw, metrics=["n_curated"])
    units = units[units.tauc == ep][["well_uid", "arm", "response"]].rename(
        columns={"response": "d_units"})
    for m, marker in zip(M.MIGRATION_METRICS, ("o", "^")):
        sub = resp[(resp.metric == m) & (resp.tauc == ep)]
        j = sub.merge(units[["well_uid", "d_units"]], on="well_uid", how="inner")
        j = j[j.d_units.notna() & j.response.notna()]
        if len(j) < 3:
            continue
        rho, p = spearmanr(j.d_units, j.response)
        for _, r in j.iterrows():
            ax.scatter(r.d_units, r.response, marker=marker, s=18,
                       color=RS.group_color(r.arm), alpha=0.85, lw=0.3,
                       edgecolor="white", zorder=3)
        ax.annotate(f"{'∥' if m.endswith('burstward') else '⊥'}  ρ={rho:+.2f} p={p:.3f}",
                    xy=(0.03, 0.97 if marker == "o" else 0.88),
                    xycoords="axes fraction", va="top", fontsize=6, color=RS.INK)
        out_rows.append(dict(panel="units_corr", metric=m, value=rho, n=len(j),
                             arm="", tauc=ep, p=p))
    ax.axhline(0, ls="--", color="0.6", lw=0.8)
    ax.axvline(0, ls="--", color="0.6", lw=0.8)
    ax.set_xlabel("Δ log₂ curated units", fontsize=7)
    ax.set_ylabel("drift response (SD)", fontsize=7)
    ax.set_title("b  Drift vs unit loss (wells)", loc="left",
                 fontweight="bold", fontsize=8, color=RS.INK)
    # Shape carries the projection, colour the arm — spell both out, since the
    # rho annotations above are the only other thing distinguishing them.
    handles = [plt.Line2D([], [], ls="", marker=mk, ms=4, color=RS.MUTED, label=lb)
               for mk, lb in (("o", "∥ burstward"), ("^", "⊥ orthogonal"))]
    handles += [plt.Line2D([], [], ls="", marker="s", ms=4,
                           color=RS.group_color(a), label=a) for a in D.MAIN_ARMS]
    ax.legend(handles=handles, fontsize=5, loc="lower right", ncol=2,
              handletextpad=0.3, columnspacing=0.8)

    # -- (c) raw vs adjusted DiD -------------------------------------------- #
    ax = axes[1, 0]
    raw, adj = M.did(ctx), M.did(ctx, adjust=True)
    _paired_bars(ax, raw, adj, "raw (primary)", "unit-adjusted", RS)
    ax.set_title("c  Adjusting for unit loss barely moves it", loc="left",
                 fontweight="bold", fontsize=8, color=RS.INK)
    for tag, tbl in (("did_raw", raw), ("did_adjusted", adj)):
        for _, r in tbl.iterrows():
            out_rows.append(dict(panel=tag, arm=r.arm, metric=r.metric,
                                 value=r.did, p=r.p_vs_control, q=r.q_bh,
                                 n=r.n_chips_paired, tauc=r.endpoint_tau))

    # -- (d) feature-scaling sensitivity ------------------------------------ #
    ax = axes[1, 1]
    drop = M.did(ctx, drop_low_variance=True)
    _paired_bars(ax, raw, drop, "all 25 features", "low-variance dropped", RS)
    ax.set_title("d  ∥ is robust to feature scaling, ⊥ is imprecise", loc="left",
                 fontweight="bold", fontsize=8, color=RS.INK)
    for _, r in drop.iterrows():
        out_rows.append(dict(panel="did_drop_low_variance", arm=r.arm,
                             metric=r.metric, value=r.did, p=r.p_vs_control,
                             q=r.q_bh, n=r.n_chips_paired, tauc=r.endpoint_tau))

    fig.tight_layout()
    return fig, pd.DataFrame(out_rows)


def _paired_bars(ax, a, b, label_a: str, label_b: str, RS) -> None:
    """Two DiD estimates side by side for every (arm, metric)."""
    import numpy as np

    keys = [(r.arm, r.metric) for _, r in a.iterrows()]
    x = np.arange(len(keys))
    va = [float(a[(a.arm == k[0]) & (a.metric == k[1])].did.iloc[0]) for k in keys]
    vb = []
    for k in keys:
        s = b[(b.arm == k[0]) & (b.metric == k[1])]
        vb.append(float(s.did.iloc[0]) if len(s) else np.nan)
    ax.bar(x - 0.19, va, width=0.36, color=[RS.group_color(k[0]) for k in keys],
           label=label_a, zorder=3)
    ax.bar(x + 0.19, vb, width=0.36, color=[RS.group_color(k[0]) for k in keys],
           alpha=0.45, hatch="///", edgecolor="white", linewidth=0.4,
           label=label_b, zorder=3)
    ax.axhline(0, ls="--", color="0.5", lw=0.8, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k[0].replace('IVH_', '')}\n{'∥' if k[1].endswith('burstward') else '⊥'}"
                        for k in keys], fontsize=6)
    ax.set_ylabel("DiD (SD units)", fontsize=7)
    ax.legend(fontsize=5.5, loc="best")


if __name__ == "__main__":
    raise SystemExit(panel_main(__name__))
