"""Per-well surrogate null for burst calling.

The burst detector's decisions rest on hand-picked constants — most importantly
``burst_gate_threshold = 0.4`` on ``posterior_peak``. This module provides the
data-derived alternative: a null distribution built from the well's own data, so
"is this co-activation more than coincidence?" is answered per well rather than
against a constant.

The surrogate
-------------
Circularly shift each unit's *posterior row* by an independent random offset.
Each unit keeps its own burst-state occupancy and dwell structure exactly; only
the temporal alignment *between* units is destroyed. ``post_frac_gt_0_5`` under
that null is therefore precisely "how much simultaneous bursting arises from
coincidence alone, given these units' individual burst statistics".

Shifting posteriors rather than spikes is what makes this cheap: no HMM refit, so
one well is O(n_units x n_bins) per shuffle — about a second at 200 shuffles,
against minutes for a spike-level surrogate. It follows the circular-shift
pattern already used for STTC nulls in :mod:`yuxin_mea.analysis.connectivity`,
including the deterministic per-shuffle seeding that keeps results reproducible
under parallelism.

Three statistics, not one
------------------------
A single percentile cannot serve every decision, and reusing one would silently
mis-calibrate the others:

``thr_bin``
    Per-*bin* threshold: an upper percentile of the pooled null ``post_frac``.
    This is the "how much co-activation is unremarkable" level.
``presence``
    Is there any burst at all? Compares the observed **longest run** above
    ``thr_bin`` against the null distribution of *that same statistic*.
    Deliberately not the null of maxima: over ~10^4 bins the single most
    co-active bin is almost always "unusual" (measured median p = 0.005 on wells
    with no population-firing elevation at all), whereas requiring *sustained*
    co-activation separates real wells cleanly — observed longest run median 58
    bins vs a null p99 of 21, against 2 vs 4 on noise wells.
``run_len``
    Minimum event duration, as the upper percentile of the null run-length
    distribution. **Conditional on** ``thr_bin`` by construction — runs are
    defined relative to it — so this is not independent evidence, it is the
    "how long do chance runs get at this threshold" companion.
``cluster``
    Null distribution of a *cluster mean* ``post_frac``, drawn separately. A
    mean over many bins concentrates far more tightly than a max, so comparing a
    cluster mean against a peak-derived threshold would admit almost everything.

Measured limits
---------------
* ``post_frac`` is quantized at ``1 / n_units``; with ``min_fit_units = 15`` the
  floor is 0.067, and low-unit wells are exactly the noise-prone ones. Where the
  observed statistic ties the null threshold the test has no resolution — report
  ``p_value``, never a bare boolean.
* On wells with no population-firing elevation this null returns "bursts
  present" ~33% of the time, against ~9% for the hand-set gate. It is better
  *calibrated* (its threshold tracks the well) but not, on its own, better at
  rejecting noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class NullResult:
    """Outcome of :func:`posterior_shift_null`.

    thr_bin
        Per-bin null threshold on ``post_frac``.
    observed_run, null_run
        Observed longest supra-threshold run and the null distribution of the
        same statistic (one entry per shuffle).
    p_value
        Empirical p for the presence test, ``(#null >= observed + 1)/(n + 1)``.
        Never zero, so it is safe to log.
    significant
        ``observed_run > percentile(null_run, presence_percentile)``. A
        convenience, not a substitute for ``p_value`` — see the module docstring
        on quantization.
    min_run_bins
        Upper percentile of the null run-length distribution: events shorter than
        this are no longer than chance produces.
    cluster_thr
        Upper percentile of the null *cluster-mean* distribution, for selecting
        burst clusters.
    observed
        The observed per-bin ``post_frac`` trace, returned so callers need not
        recompute it.
    n_units
        Units contributing (rows that were not entirely NaN).
    degenerate
        True when the well could not support a null (fewer than two fit units, or
        no bins). Every field is then a safe no-op: nothing is significant.
    """

    thr_bin: float
    observed_run: int
    null_run: np.ndarray
    p_value: float
    significant: bool
    min_run_bins: int
    cluster_thr: float
    observed: np.ndarray
    n_units: int
    degenerate: bool = False
    params: dict = field(default_factory=dict)


def _max_run(mask: np.ndarray) -> int:
    """Length of the longest contiguous True run."""
    if mask.size == 0 or not mask.any():
        return 0
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return int((np.where(d == -1)[0] - np.where(d == 1)[0]).max())


def _runs(mask: np.ndarray) -> np.ndarray:
    if mask.size == 0 or not mask.any():
        return np.zeros(0, dtype=int)
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.where(d == -1)[0] - np.where(d == 1)[0]


def posterior_shift_null(
    posteriors: np.ndarray,
    *,
    n_shuffle: int = 200,
    random_state: int = 42,
    burst_threshold: float = 0.5,
    bin_percentile: float = 99.9,
    presence_percentile: float = 99.0,
    run_percentile: float = 99.0,
    cluster_percentile: float = 99.0,
) -> NullResult:
    """Build the surrogate null for one well.

    Parameters
    ----------
    posteriors
        ``(n_units, n_bins)`` per-unit p(burst) matrix — ``MLBurstTrace.posterior_matrix``.
        Rows that are entirely NaN (units the HMM skipped) are dropped; partial
        NaNs are treated as not-bursting, matching ``_posterior_aggregates``.
    n_shuffle
        Surrogate count. 200 gives a stable 99th percentile; the cost is linear.
    random_state
        Base seed. Shuffle *k* uses ``random_state + k``, so results are
        reproducible regardless of execution order — the convention in
        ``connectivity.sttc_significance``.
    burst_threshold
        Per-unit p(burst) above which a unit counts as bursting in a bin. 0.5
        matches the ``post_frac_gt_0_5`` feature the selector ranks on.

    The remaining percentiles are statistical conventions rather than tuned
    magnitudes; they are exposed so their influence can be tested, not so they
    can be fitted.
    """
    P = np.asarray(posteriors, dtype=float)
    if P.ndim != 2:
        raise ValueError(f"posteriors must be 2-D (n_units, n_bins); got {P.shape}")

    keep = ~np.isnan(P).all(axis=1)
    B = np.nan_to_num(P[keep], nan=0.0) > float(burst_threshold)
    n_u, n_b = B.shape

    params = {
        "n_shuffle": int(n_shuffle), "random_state": int(random_state),
        "burst_threshold": float(burst_threshold),
        "bin_percentile": float(bin_percentile),
        "presence_percentile": float(presence_percentile),
        "run_percentile": float(run_percentile),
        "cluster_percentile": float(cluster_percentile),
    }

    if n_u < 2 or n_b < 2:
        # Not enough to shuffle against. Return a null that declares nothing
        # significant rather than raising: a well with one fit unit is a real
        # occurrence, and the caller should get "no evidence", not an exception.
        return NullResult(
            thr_bin=float("inf"), observed_run=0, null_run=np.zeros(0),
            p_value=1.0, significant=False, min_run_bins=0,
            cluster_thr=float("inf"),
            observed=B.sum(axis=0) / max(n_u, 1) if n_b else np.zeros(0),
            n_units=int(n_u), degenerate=True, params=params,
        )

    observed = B.sum(axis=0) / n_u

    surrogate = np.empty((int(n_shuffle), n_b), dtype=np.float32)
    for k in range(int(n_shuffle)):
        rng = np.random.default_rng(int(random_state) + k)
        offsets = rng.integers(0, n_b, size=n_u)
        # Vectorised per-row circular shift: build the gathered column index once
        # rather than calling np.roll in a Python loop over units.
        idx = (np.arange(n_b)[None, :] - offsets[:, None]) % n_b
        surrogate[k] = np.take_along_axis(B, idx, axis=1).sum(axis=0) / n_u

    thr_bin = float(np.percentile(surrogate.ravel(), float(bin_percentile)))

    null_run = np.array([_max_run(surrogate[k] > thr_bin) for k in range(int(n_shuffle))])
    observed_run = _max_run(observed > thr_bin)
    p_value = float((np.sum(null_run >= observed_run) + 1) / (int(n_shuffle) + 1))
    significant = bool(observed_run > np.percentile(null_run, float(presence_percentile)))

    all_null_runs = np.concatenate(
        [_runs(surrogate[k] > thr_bin) for k in range(int(n_shuffle))]
    ) if n_shuffle else np.zeros(0, dtype=int)
    min_run_bins = int(np.percentile(all_null_runs, float(run_percentile))) if all_null_runs.size else 1

    # Cluster-mean null: the mean of a random *contiguous* window concentrates far
    # more tightly than a max, which is why this cannot reuse thr_bin. Window
    # length is the observed run so the comparison is like-for-like.
    w = max(int(observed_run), 1)
    if w < n_b:
        csum = np.concatenate([np.zeros((int(n_shuffle), 1)), np.cumsum(surrogate, axis=1)], axis=1)
        means = (csum[:, w:] - csum[:, :-w]) / w
        cluster_thr = float(np.percentile(means.ravel(), float(cluster_percentile)))
    else:
        cluster_thr = float(np.percentile(surrogate.mean(axis=1), float(cluster_percentile)))

    return NullResult(
        thr_bin=thr_bin, observed_run=int(observed_run), null_run=null_run,
        p_value=p_value, significant=significant, min_run_bins=max(min_run_bins, 1),
        cluster_thr=cluster_thr, observed=observed, n_units=int(n_u),
        degenerate=False, params=params,
    )
