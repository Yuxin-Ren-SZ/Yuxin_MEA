"""S7b — direction of the resting-centroid migration, and the tests on it."""
from __future__ import annotations

from ..panel_base import panel_main

NAME = "S7b_drift_direction"
FIGSIZE = (7.2, 2.9)
CAPTION = (
    "Direction of the resting-state centroid's migration at the τ+14 endpoint. "
    "(a) Rose of the migration angle, measured in the cohort-shared plane whose x axis "
    "is the baseline resting-to-bursting contrast and whose y axis is the leading "
    "direction of Control's own post-treatment movement. 0° means the resting state "
    "moved toward the kind of activity that makes a burst, 180° directly away from it. "
    "Each spoke is one well; the heavy arrow is the arm's circular mean, its length the "
    "mean resultant R (1 = every well pointing the same way, 0 = no common direction). "
    "p is a Rayleigh test against a uniform distribution of angles. Every arm has a "
    "common direction (Control R = 0.81, IVH_Late 0.99, IVH_Early 1.00; all p ≤ 0.007), "
    "and both IVH means sit about 20° further round from the burst axis than Control's "
    "(Control 85°, IVH_Late 103°, IVH_Early 105°) — the same rotation the burstward "
    "difference-in-differences in (b) puts a number on. "
    "(b, c) Difference-in-differences of the two signed projections at the endpoint: "
    "wells faint, per-chip means bold, bar and whisker the mean over chips with a 95% "
    "t interval on 3 chips. Both IVH arms drift further from the burst state than "
    "Control does, on every chip (IVH_Late Δ = −1.24 SD, p = 0.024; IVH_Early Δ = "
    "−3.42 SD on 4 wells, p = 0.058), but neither survives correction across the "
    "two-metric family, so both are marked △ rather than *. Note the sign: Control "
    "also moves away from the burst state as it matures, so a negative value means "
    "that movement is exaggerated under IVH, not that the direction is reversed. "
    "The orthogonal projection shows nothing under any variant tried and its size is "
    "poorly pinned down (S7c). Length and angle are functions of these two projections "
    "and are reported as descriptives only, never separately tested."
)


def _rayleigh(angles_rad):
    """Rayleigh test for a common direction. ``(R, p)``.

    scipy ships the Rayleigh *distribution* but no Rayleigh *test*, so this is
    the standard small-sample series (Zar, Biostatistical Analysis), hand-rolled
    the same way ``stats._bh_fdr`` is.
    """
    import numpy as np

    a = np.asarray(angles_rad, dtype=float)
    a = a[np.isfinite(a)]
    n = a.size
    if n < 2:
        return float("nan"), float("nan")
    R = float(np.abs(np.mean(np.exp(1j * a))))
    Z = n * R * R
    p = np.exp(-Z) * (1 + (2 * Z - Z * Z) / (4 * n)
                      - (24 * Z - 132 * Z**2 + 76 * Z**3 - 9 * Z**4) / (288 * n * n))
    return R, float(np.clip(p, 0.0, 1.0))


def make_fig(ctx):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from .. import migration as M
    from .. import panel_data as D
    from .. import report_style as RS
    from ..forest import did_column_panel

    fig = plt.figure(figsize=FIGSIZE)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.0], wspace=0.42)

    ep = M.endpoint(ctx)
    resp = M.response(ctx)
    did = M.did(ctx)
    rows: list[dict] = []

    # -- (a) rose of the migration angle ------------------------------------ #
    ax = fig.add_subplot(gs[0, 0], projection="polar")
    par = resp[(resp.metric == "rest_drift_burstward") & (resp.tauc == ep)]
    orth = resp[(resp.metric == "rest_drift_orth") & (resp.tauc == ep)]
    j = par[["well_uid", "arm", "response"]].rename(columns={"response": "par"}).merge(
        orth[["well_uid", "response"]].rename(columns={"response": "orth"}),
        on="well_uid", how="inner")
    j["ang"] = np.arctan2(j.orth, j.par)
    j["len"] = np.hypot(j.par, j.orth)

    rmax = float(j["len"].max()) if len(j) else 1.0
    for arm in D.MAIN_ARMS:
        sub = j[j.arm == arm]
        if sub.empty:
            continue
        col = RS.group_color(arm)
        for _, r in sub.iterrows():
            ax.plot([r.ang, r.ang], [0, r["len"]], color=col, lw=0.8, alpha=0.45,
                    zorder=2, solid_capstyle="round")
        R, p = _rayleigh(sub.ang.to_numpy())
        mean_ang = float(np.angle(np.mean(np.exp(1j * sub.ang.to_numpy()))))
        ax.annotate("", xy=(mean_ang, R * rmax), xytext=(mean_ang, 0),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.9,
                                    shrinkA=0, shrinkB=0), zorder=5)
        rows.append(dict(panel="rose", arm=arm, n_wells=len(sub),
                         mean_angle_deg=float(np.degrees(mean_ang)),
                         resultant_R=R, rayleigh_p=p,
                         median_len=float(sub["len"].median()), endpoint_tau=ep))
    ax.set_rlim(0, rmax * 1.05)
    ax.set_rticks([])
    ax.set_thetagrids([0, 90, 180, 270],
                      labels=["toward\nburst", "⊥", "away from\nburst", "⊥"],
                      fontsize=5.5)
    ax.tick_params(pad=-2)
    ax.grid(color=RS.GRID, lw=0.5)
    ax.set_title("a  Migration direction", loc="left", fontweight="bold",
                 fontsize=8, color=RS.INK, pad=10)
    txt = "\n".join(
        f"{r['arm'].replace('IVH_', 'IVH ')}: R={r['resultant_R']:.2f} p={r['rayleigh_p']:.3f}"
        for r in rows if r["panel"] == "rose")
    ax.annotate(txt, xy=(0.5, -0.16), xycoords="axes fraction", ha="center",
                va="top", fontsize=5.5, color=RS.MUTED)

    # -- (b, c) the two signed projections ---------------------------------- #
    for k, metric in enumerate(M.MIGRATION_METRICS):
        ax = fig.add_subplot(gs[0, k + 1])
        sub = did_column_panel(
            ax, metric, resp[resp.metric.isin(M.MIGRATION_METRICS)], did,
            endpoint=ep, groups=D.MAIN_ARMS,
            ylabel="Δ drift vs baseline (SD)", show_ylabel=(k == 0),
            title="b  ∥ burstward" if k == 0 else "c  ⊥ orthogonal")
        for _, r in sub.iterrows():
            rows.append(dict(panel="did", arm=r.arm, metric=r.metric,
                             endpoint_tau=r.endpoint_tau,
                             n_chips=r.n_chips_paired, n_wells=r.n_wells,
                             did=r.did, p=r.p_vs_control, q=r.q_bh,
                             chip_consistent=r.chip_consistent))

    fig.tight_layout()
    return fig, pd.DataFrame(rows)


if __name__ == "__main__":
    raise SystemExit(panel_main(__name__))
