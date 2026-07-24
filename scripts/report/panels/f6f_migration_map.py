"""F6f — the resting-centroid migration of every well, on one shared pair of axes."""
from __future__ import annotations

from ..panel_base import panel_main

NAME = "F6f_migration_map"
FIGSIZE = (3.6, 3.0)
CAPTION = (
    "Migration of the resting-state centroid, measured rather than illustrated. Panel B "
    "shows this drift as arrows in a UMAP fitted separately for each well, where length "
    "and angle carry no comparable meaning. Here the same displacement is measured in "
    "the 25-dimensional bin feature space the detector clusters in, which is metric and "
    "whose axes mean the same thing in every well. The horizontal axis is the baseline "
    "resting-to-bursting contrast — right is toward the kind of activity that makes a "
    "burst — and the vertical axis the leading direction of Control's own post-treatment "
    "movement; both are fixed on baseline or Control data alone, so the frame cannot be "
    "shaped by the treated arms. Units are standard deviations of the resting state's "
    "own baseline scatter, and every well starts at the origin by construction. Faint "
    "lines are single wells over successive treatment days, heavy lines the per-chip "
    "mean path with a dot at the τ+14 endpoint; faint lines are each well's own "
    "migration vector from baseline to that endpoint. Axes are drawn to equal scale so "
    "the angles are true. All three arms drift leftward as they mature — away from the "
    "burst state — and both IVH arms drift further than Control does. "
    "Statistics, and the coverage and robustness caveats these paths inherit, are in "
    "Figure S7."
)


def make_fig(ctx):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from .. import migration as M
    from .. import panel_data as D
    from .. import report_style as RS
    from .. import stats as S

    fig, ax = plt.subplots(figsize=FIGSIZE)
    dr = M.drift_table(ctx)
    ep = M.endpoint(ctx)
    dr = dr[dr.tau > 0].copy()
    dr["tauc"] = pd.to_numeric(S._tau_bin(dr.tau), errors="coerce").astype(float)
    dr = dr[dr.tauc <= ep]

    rows: list[dict] = []
    ax.axhline(0, ls="--", color=RS.GRID, lw=0.8, zorder=1)
    ax.axvline(0, ls="--", color=RS.GRID, lw=0.8, zorder=1)

    # Faint per-well migration vectors: origin to that well's endpoint position.
    # Drawn as vectors rather than as the recording-by-recording path, which is
    # a zigzag at this many wells and hides the chip means underneath it.
    end = (dr[dr.tauc == ep]
           .groupby(["well_uid", "arm"], as_index=False)
           [["rest_drift_burstward", "rest_drift_orth"]].mean())
    for _, r in end.iterrows():
        ax.plot([0, r.rest_drift_burstward], [0, r.rest_drift_orth], "-",
                color=RS.group_color(r.arm), lw=0.6, alpha=0.40, zorder=2,
                solid_capstyle="round")

    # Per-chip mean paths: the biological replicates the test is computed over.
    # Every path starts at the origin, where each well sits at baseline by
    # construction, so the drawn length is the whole displacement.
    for arm in D.MAIN_ARMS:
        a = dr[dr.arm == arm]
        if a.empty:
            continue
        col = RS.group_color(arm)
        for chip, sub in a.groupby("sample_id"):
            m = (sub.groupby("tauc")[["rest_drift_burstward", "rest_drift_orth"]]
                 .mean().sort_index())
            if m.empty:
                continue
            xs = np.concatenate([[0.0], m.rest_drift_burstward.to_numpy()])
            ys = np.concatenate([[0.0], m.rest_drift_orth.to_numpy()])
            ax.plot(xs, ys, "-", color=col, lw=1.7, alpha=0.95, zorder=5,
                    solid_capstyle="round")
            ax.plot(xs[-1], ys[-1], "o", ms=4.5, mfc=col, mec="white",
                    mew=0.7, zorder=6)
            for tc, r in m.iterrows():
                rows.append(dict(arm=arm, chip=chip, tauc=float(tc),
                                 burstward=r.rest_drift_burstward,
                                 orth=r.rest_drift_orth,
                                 n_wells=int(sub[sub.tauc == tc].well_uid.nunique())))

    ax.plot(0, 0, "+", color=RS.INK, ms=7, mew=1.2, zorder=7)
    # Equal aspect is not cosmetic here: the panel's claim is about direction,
    # and unequal scales would draw every angle wrong.
    # ``datalim`` lets matplotlib widen whichever axis it needs to fill the box,
    # instead of letterboxing a symmetric square around one far endpoint — the
    # drift is one-sided, so a symmetric range would leave half the panel empty.
    ax.set_aspect("equal", adjustable="datalim")
    xs = end.rest_drift_burstward.to_numpy(float)
    ys = end.rest_drift_orth.to_numpy(float)
    padx = 0.08 * (np.nanmax(xs) - np.nanmin(xs)) + 0.5
    pady = 0.08 * (np.nanmax(ys) - np.nanmin(ys)) + 0.5
    ax.set_xlim(min(np.nanmin(xs), 0) - padx, max(np.nanmax(xs), 0) + padx)
    ax.set_ylim(min(np.nanmin(ys), 0) - pady, max(np.nanmax(ys), 0) + pady)
    ax.set_xlabel("← away from burst state   ∥   toward →  (SD)", fontsize=6.5)
    ax.set_ylabel("orthogonal ⊥  (SD)", fontsize=6.5)
    ax.set_title("Resting-centroid migration", loc="left", fontweight="bold",
                 fontsize=8, color=RS.INK)
    handles = [plt.Line2D([], [], color=RS.group_color(a), lw=1.6, label=a)
               for a in D.MAIN_ARMS]
    ax.legend(handles=handles, fontsize=5.5, loc="best", frameon=False)
    ax.annotate(f"to τ+{ep:g} · faint = well vectors, bold = chip paths",
                xy=(0.99, 0.01), xycoords="axes fraction", ha="right",
                va="bottom", fontsize=5.5, color=RS.MUTED)
    fig.tight_layout()
    return fig, pd.DataFrame(rows)


if __name__ == "__main__":
    raise SystemExit(panel_main(__name__))
