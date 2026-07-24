"""S7a — how far the resting centroid travels, against its own baseline wander."""
from __future__ import annotations

from ..panel_base import panel_main

NAME = "S7a_drift_length"
FIGSIZE = (6.6, 2.7)
CAPTION = (
    "Length of the resting-centroid migration, in units of the baseline scatter of the "
    "resting state itself. (a) Displacement from the well's own pre-treatment resting "
    "centroid against treatment day: line and ring are the median over wells with a 95% "
    "bootstrap interval, open rings mark bins resting on a single well. The shaded band "
    "is the measured noise floor — how far the centroid moves between baseline "
    "recordings of the same untreated well, before anything is done to it (median 3.2 "
    "SD in Control, 4.3 and 4.6 in the IVH arms). Displacement only means something "
    "above that band. (b) The same quantity with every well anchored on its single last "
    "baseline recording instead of the mean of all of them. Control wells carry up to "
    "four usable baseline recordings and the IVH arms at most two, so the mean anchor is "
    "estimated more precisely in Control and inflates length unevenly across arms; the "
    "uniform anchor removes that asymmetry at the cost of a noisier reference. Length is "
    "a function of the two signed projections tested in S7b and carries no separate "
    "test of its own, so no significance glyph is drawn here. Late bins are thin and "
    "arm-biased — see S7c."
)


def make_fig(ctx):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from .. import migration as M
    from .. import panel_data as D
    from .. import report_style as RS
    from ..trajectory import DEFAULT_TAU_EDGES, plot_trajectory

    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    rows: list[dict] = []
    floor = M.noise_floor(ctx)

    for ax, anchor, title in (
        (axes[0], "mean", "a  Displacement from baseline"),
        (axes[1], "last", "b  Uniform single-recording anchor"),
    ):
        tw = M.tidy_with_drift(ctx, anchor=anchor)
        traj = plot_trajectory(
            ax, tw, "rest_drift_len", D.MAIN_ARMS, tau_edges=DEFAULT_TAU_EDGES,
            ylabel="Rest-centroid displacement (SD)", legend=(anchor == "mean"),
            band=True)
        if len(floor):
            lo = float(floor["median"].min())
            hi = float(floor["median"].max())
            ax.axhspan(0, hi, color=RS.QC_NA, alpha=0.55, lw=0, zorder=0)
            ax.annotate(f"baseline wander {lo:.1f}–{hi:.1f} SD",
                        xy=(0.02, hi), xycoords=("axes fraction", "data"),
                        xytext=(0, 2), textcoords="offset points",
                        fontsize=5.5, color=RS.MUTED, va="bottom")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8, color=RS.INK)
        if anchor != "mean":
            ax.set_ylabel("")
        ax.annotate("descriptive — tested in S7b", xy=(0.99, 0.01),
                    xycoords="axes fraction", ha="right", va="bottom",
                    fontsize=5.5, color=RS.MUTED)
        for _, r in traj.iterrows():
            rows.append(dict(anchor=anchor, arm=r.arm, tauc=r.tauc,
                             median=r["median"], lo=r.lo, hi=r.hi,
                             n_wells=r.n_wells))

    for _, r in floor.iterrows():
        rows.append(dict(anchor="noise_floor", arm=r.arm, tauc=np.nan,
                         median=r["median"], lo=np.nan, hi=r.p90,
                         n_wells=r.n_wells))

    fig.tight_layout()
    return fig, pd.DataFrame(rows)


if __name__ == "__main__":
    raise SystemExit(panel_main(__name__))
