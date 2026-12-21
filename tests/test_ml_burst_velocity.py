"""Tests for the state-space velocity feature block."""
from __future__ import annotations

import numpy as np
import pytest

from yuxin_mea.analysis.ml_burst_velocity import (
    build_velocity_features,
    correlation_with_existing,
    scale_velocity_block,
    velocity_names_for,
)


def _straight_line(n: int = 400, dim: int = 5, step: float = 0.1) -> np.ndarray:
    d = np.zeros((n, dim))
    d[:, 0] = step
    return np.cumsum(d, axis=0)


def test_names_match_built_columns():
    Z = _straight_line()
    _, names = build_velocity_features(Z)
    assert names == velocity_names_for()


def test_straight_trajectory_is_directed_and_unaccelerated():
    Z = _straight_line(step=0.1)
    V, names = build_velocity_features(Z, smooth_sigma_bins=0.0)
    col = dict(zip(names, V.T))
    assert np.allclose(col["speed_lag1"], 0.1)
    assert np.allclose(col["speed_lag2"], 0.2)
    assert np.allclose(col["accel"], 0.0, atol=1e-12)
    assert np.allclose(col["dir_coherence"], 1.0)
    assert np.allclose(col["straightness_lag4"], 1.0)


def test_stationary_jitter_is_incoherent():
    rng = np.random.default_rng(0)
    Z = rng.normal(0, 0.1, (2000, 5))
    V, names = build_velocity_features(Z, smooth_sigma_bins=0.0)
    col = dict(zip(names, V.T))
    # White noise gives anti-correlated consecutive steps, and a path that goes
    # nowhere: both are far from the directed-transit signature above.
    assert col["dir_coherence"].mean() < 0.0
    assert col["straightness_lag4"].mean() < 0.5


def test_straightness_is_bounded():
    rng = np.random.default_rng(1)
    for Z in (_straight_line(), rng.normal(0, 1.0, (500, 5))):
        V, names = build_velocity_features(Z, smooth_sigma_bins=0.0)
        for name, col in zip(names, V.T):
            if name.startswith("straightness"):
                assert col.min() >= 0.0
                assert col.max() <= 1.0 + 1e-9


def test_step_change_produces_acceleration_spike():
    Z = np.zeros((300, 4))
    Z[150:] = 5.0  # instantaneous jump
    V, names = build_velocity_features(Z, smooth_sigma_bins=0.0)
    accel = V[:, names.index("accel")]
    assert accel.argmax() in (150, 151)
    assert accel[150:152].max() > 10 * np.median(accel)


def test_constant_input_is_finite_and_zero():
    Z = np.full((200, 6), 3.0)
    V, _ = build_velocity_features(Z)
    assert np.isfinite(V).all()
    assert np.allclose(V, 0.0)


def test_short_input_does_not_crash():
    for n in (1, 2, 3):
        V, names = build_velocity_features(np.zeros((n, 4)))
        assert V.shape == (n, len(names))
        assert np.isfinite(V).all()


def test_scale_velocity_block_hits_the_requested_variance_share():
    rng = np.random.default_rng(2)
    V = rng.normal(0, 7.0, (1000, 7))  # deliberately wrong scale
    for weight in (0.1, 0.25, 1.0):
        S = scale_velocity_block(V, n_base_features=25, weight=weight)
        assert S.var(axis=0).sum() == pytest.approx(weight * 25, rel=1e-6)


def test_scale_velocity_block_tolerates_constant_columns():
    V = np.hstack([np.random.default_rng(3).normal(0, 1, (100, 2)), np.zeros((100, 1))])
    S = scale_velocity_block(V, 25, 0.25)
    assert np.isfinite(S).all()


def test_correlation_with_existing_reports_present_columns_only():
    rng = np.random.default_rng(4)
    Z = rng.normal(0, 1, (500, 3))
    V, vnames = build_velocity_features(Z)
    X = rng.normal(0, 1, (500, 2))
    names = ["dPFR_short", "unrelated"]
    corr = correlation_with_existing(V, vnames, X, names)
    assert set(corr) == set(vnames)
    for row in corr.values():
        assert set(row) == {"dPFR_short"}
        assert all(0.0 <= v <= 1.0 for v in row.values())
