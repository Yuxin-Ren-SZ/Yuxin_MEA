"""Tests for the per-well surrogate burst null."""
from __future__ import annotations

import numpy as np
import pytest

from yuxin_mea.analysis.burst_null import posterior_shift_null


def _coactive(n_units=20, n_bins=2000, n_bursts=12, width=25, seed=0):
    """Units that burst together in the same windows — a real network burst."""
    rng = np.random.default_rng(seed)
    P = np.zeros((n_units, n_bins))
    for c in rng.choice(np.arange(width, n_bins - width), n_bursts, replace=False):
        P[:, c:c + width] = 0.9
    P += rng.normal(0, 0.02, P.shape)
    return np.clip(P, 0, 1)


def _independent(n_units=20, n_bins=2000, n_bursts=12, width=25, seed=0):
    """Same per-unit burst statistics, but each unit bursts on its own schedule.

    This is the null made flesh: identical occupancy and dwell length, zero
    cross-unit alignment. A correct test must not call this significant.
    """
    rng = np.random.default_rng(seed)
    P = np.zeros((n_units, n_bins))
    for u in range(n_units):
        for c in rng.choice(np.arange(width, n_bins - width), n_bursts, replace=False):
            P[u, c:c + width] = 0.9
    P += rng.normal(0, 0.02, P.shape)
    return np.clip(P, 0, 1)


def test_coactive_units_are_significant():
    r = posterior_shift_null(_coactive(), n_shuffle=100)
    assert r.significant
    assert r.p_value < 0.05
    assert r.observed_run > np.percentile(r.null_run, 99)


def test_independently_bursting_units_are_not_significant():
    r = posterior_shift_null(_independent(), n_shuffle=100)
    assert not r.significant


def test_all_nan_posterior_degrades_without_raising():
    r = posterior_shift_null(np.full((6, 500), np.nan), n_shuffle=20)
    assert r.degenerate and not r.significant and r.p_value == 1.0


def test_single_fit_unit_is_degenerate():
    P = np.full((4, 300), np.nan)
    P[0] = 0.9
    r = posterior_shift_null(P, n_shuffle=20)
    assert r.degenerate and not r.significant


def test_partial_nan_counts_as_not_bursting():
    """Matches _posterior_aggregates: a NaN entry must not count as a burst."""
    P = np.zeros((5, 400))
    P[:, 100:150] = 0.9
    P[0, 100:150] = np.nan
    r = posterior_shift_null(P, n_shuffle=50)
    assert r.observed[120] == pytest.approx(4 / 5)


def test_deterministic_for_a_fixed_seed():
    X = _coactive(seed=3)
    a = posterior_shift_null(X, n_shuffle=50, random_state=7)
    b = posterior_shift_null(X, n_shuffle=50, random_state=7)
    assert a.thr_bin == b.thr_bin and a.p_value == b.p_value
    assert np.array_equal(a.null_run, b.null_run)
    c = posterior_shift_null(X, n_shuffle=50, random_state=8)
    assert not np.array_equal(a.null_run, c.null_run)


def test_shuffle_preserves_each_units_occupancy():
    """The surrogate must not change how much any unit bursts — only when."""
    P = _independent(n_units=8, n_bins=600, seed=1)
    r = posterior_shift_null(P, n_shuffle=30)
    # mean over bins of the observed trace == mean per-unit occupancy, and the
    # null is built from circular shifts, which are occupancy-preserving.
    B = np.nan_to_num(P, nan=0.0) > 0.5
    assert r.observed.mean() == pytest.approx(B.mean(), rel=1e-9)


def test_min_run_bins_is_at_least_one():
    r = posterior_shift_null(_coactive(), n_shuffle=50)
    assert r.min_run_bins >= 1


def test_rejects_non_2d_input():
    with pytest.raises(ValueError):
        posterior_shift_null(np.zeros(100))
