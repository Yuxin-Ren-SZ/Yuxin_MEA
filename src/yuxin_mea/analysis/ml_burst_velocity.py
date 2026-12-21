"""State-space velocity features for the ML burst detector.

The bin-level feature matrix (:mod:`ml_burst_features`) describes *where* the
network is in state space at each bin. It says almost nothing about *how fast*
it is moving or *whether it is going anywhere*. A resting network jitters around
one point; a network entering a burst sweeps along a directed path
(onset → peak → decay). Both can sit at similar feature magnitudes for a while,
which is part of why a density clusterer shatters the burst trajectory.

This module adds the missing kinematics, computed in the **z-normed feature
space** rather than in a UMAP embedding:

``speed_lag{k}``
    ``‖z_t − z_{t−k}‖`` — how far the state moved over k bins.
``accel``
    ``‖Δz_t − Δz_{t−1}‖`` — change in the displacement vector.
``dir_coherence``
    ``cos(Δz_t, Δz_{t−1})`` — +1 for directed transit, ~0 for jitter in place,
    −1 for reversal. This is the vector half of "velocity" and is usually more
    discriminating than speed alone.
``straightness_lag{k}``
    ``‖z_t − z_{t−k}‖ / Σ‖z_i − z_{i−1}‖`` over the same k bins — net
    displacement divided by path length. 1.0 is a straight sweep, ~0 is a random
    walk that ends where it started. The multi-bin generalisation of
    ``dir_coherence``.

Why feature space and not the UMAP embedding
--------------------------------------------
UMAP coordinates have arbitrary, spatially non-uniform scale, so ``‖Δembedding‖``
is not a physical speed: its magnitude shifts with the seed and with the
umap-learn/pynndescent/numba versions. Deriving pass-2 inputs from pass-1
coordinates would also make the final clustering depend on pass-1 stochasticity
twice. The z-normed space is scale-free and deterministic, so these columns are
reproducible in a way embedding-derived ones cannot be.

Relation to the existing derivative columns
-------------------------------------------
``ml_burst_features`` already carries ``dPFR_short/long``,
``dParticipation_short/long`` and ``dLLR_short/long`` — smoothed first
differences of *three individual* signals. The columns here are norms and angles
of the *full 25-D displacement vector*, so they are not redundant with those
three, but the overlap should be checked empirically before shipping (see
``correlation_with_existing``).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

# Displacement magnitudes below this (in z units) are treated as "not moving",
# so the cosine of a numerically meaningless direction is reported as 0 rather
# than as noise amplified to ±1.
_ZERO_STEP = 1e-9


def _lagged_difference(Z: np.ndarray, lag: int) -> np.ndarray:
    """``Z[t] - Z[t-lag]`` with edge padding at the start.

    The first ``lag`` rows repeat the first computable difference, matching the
    ``prepend`` convention in ``ml_burst_features._temporal_derivatives`` so the
    new columns line up with the existing derivative columns.
    """
    lag = max(1, int(lag))
    D = np.empty_like(Z, dtype=float)
    if Z.shape[0] <= lag:
        D[:] = 0.0
        return D
    D[lag:] = Z[lag:] - Z[:-lag]
    D[:lag] = D[lag]
    return D


def _row_norm(D: np.ndarray) -> np.ndarray:
    return np.linalg.norm(D, axis=1)


def build_velocity_features(
    Z: np.ndarray,
    *,
    lags: tuple[int, ...] = (1, 2, 4),
    smooth_sigma_bins: float = 1.5,
    include_cosine: bool = True,
    include_accel: bool = True,
    include_straightness: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Kinematic columns for the z-normed bin-level feature matrix.

    Parameters
    ----------
    Z
        (n_bins, n_features) z-normed feature matrix — the output of
        ``ml_burst_cluster._znorm_with_stats``, i.e. the exact space the
        clusterer sees. Passing the raw (un-normed) matrix would let whichever
        feature has the largest units dominate every norm.
    lags
        Bin lags at which to measure displacement. ``1`` is the instantaneous
        step; larger lags see slow drift that the 1-bin step misses.
    smooth_sigma_bins
        Gaussian smoothing applied to each output column. Matches
        ``deriv_sigma_short_bins`` so the columns are comparable to the existing
        derivative features. Set to 0 to disable.
    include_cosine, include_accel, include_straightness
        Toggle individual column groups.

    Returns
    -------
    V : (n_bins, n_velocity_features) float64
    names : list[str]
    """
    Z = np.asarray(Z, dtype=float)
    if Z.ndim != 2:
        raise ValueError(f"Z must be 2-D (n_bins, n_features); got shape {Z.shape}")
    n_bins = Z.shape[0]
    lags = tuple(int(k) for k in lags)
    if not lags:
        raise ValueError("lags must be non-empty")

    columns: list[tuple[str, np.ndarray]] = []

    step = _lagged_difference(Z, 1)
    step_norm = _row_norm(step)

    for k in lags:
        Dk = _lagged_difference(Z, k) if k != 1 else step
        columns.append((f"speed_lag{k}", _row_norm(Dk)))

    if include_accel:
        # Second difference of position == first difference of the step vector.
        accel_vec = np.empty_like(step)
        accel_vec[1:] = step[1:] - step[:-1]
        accel_vec[0] = accel_vec[1] if n_bins > 1 else 0.0
        columns.append(("accel", _row_norm(accel_vec)))

    if include_cosine:
        prev = np.empty_like(step)
        prev[1:] = step[:-1]
        prev[0] = step[0]
        denom = step_norm * _row_norm(prev)
        with np.errstate(invalid="ignore", divide="ignore"):
            cos = np.einsum("ij,ij->i", step, prev) / np.where(denom > _ZERO_STEP, denom, 1.0)
        cos = np.where(denom > _ZERO_STEP, cos, 0.0)
        columns.append(("dir_coherence", np.clip(cos, -1.0, 1.0)))

    if include_straightness:
        # Path length over the trailing k bins, via a cumulative sum of step norms.
        csum = np.concatenate([[0.0], np.cumsum(step_norm)])
        for k in lags:
            if k < 2:
                continue  # straightness over a single step is identically 1
            net = _row_norm(_lagged_difference(Z, k))
            idx = np.arange(n_bins)
            lo = np.maximum(idx - k + 1, 0)
            path = csum[idx + 1] - csum[lo]
            with np.errstate(invalid="ignore", divide="ignore"):
                s = net / np.where(path > _ZERO_STEP, path, 1.0)
            # Net displacement can never exceed path length; values above 1 only
            # arise in the first ``k`` edge-padded rows, where the padded step
            # vector is not part of the trailing path sum.
            s = np.clip(np.where(path > _ZERO_STEP, s, 0.0), 0.0, 1.0)
            columns.append((f"straightness_lag{k}", s))

    if smooth_sigma_bins and float(smooth_sigma_bins) > 0:
        sigma = float(smooth_sigma_bins)
        columns = [(name, gaussian_filter1d(col, sigma=sigma)) for name, col in columns]

    names = [name for name, _ in columns]
    V = np.column_stack([col for _, col in columns]).astype(float, copy=False)
    V = np.nan_to_num(V, nan=0.0, posinf=0.0, neginf=0.0)
    return V, names


def velocity_names_for(
    lags: tuple[int, ...] = (1, 2, 4),
    *,
    include_cosine: bool = True,
    include_accel: bool = True,
    include_straightness: bool = True,
) -> list[str]:
    """Column names without building the matrix (mirrors ``feature_names_for``)."""
    names = [f"speed_lag{int(k)}" for k in lags]
    if include_accel:
        names.append("accel")
    if include_cosine:
        names.append("dir_coherence")
    if include_straightness:
        names += [f"straightness_lag{int(k)}" for k in lags if int(k) >= 2]
    return names


def scale_velocity_block(
    V: np.ndarray,
    n_base_features: int,
    weight: float,
) -> np.ndarray:
    """Rescale ``V`` so the velocity block carries a controlled share of distance.

    Every column of the base matrix is z-normed to ~unit variance, so appending
    ``V`` raw would silently hand the velocity block
    ``n_velocity / (n_base + n_velocity)`` of the total squared Euclidean
    distance — roughly 20-25 % for a 5-7 column block on 25 base columns. That is
    an implicit weighting nobody chose.

    This first z-norms ``V`` column-wise, then scales the whole block so its
    total variance equals ``weight`` × the base block's total variance
    (``n_base_features``, since those columns are unit-variance by construction).
    ``weight=1.0`` means "velocity matters as much as all 25 base features
    combined"; ``weight=0.1`` is a light nudge.
    """
    V = np.asarray(V, dtype=float)
    if V.size == 0:
        return V
    mu = V.mean(axis=0)
    sd = V.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Vz = (V - mu) / sd
    n_vel = Vz.shape[1]
    if n_vel == 0:
        return Vz
    # Each Vz column now has unit variance -> block variance == n_vel.
    # Target block variance == weight * n_base_features.
    target = float(weight) * float(n_base_features)
    factor = np.sqrt(target / float(n_vel)) if n_vel > 0 else 1.0
    return Vz * factor


def correlation_with_existing(
    V: np.ndarray,
    velocity_names: list[str],
    X: np.ndarray,
    feature_names: list[str],
    *,
    against: tuple[str, ...] = (
        "dPFR_short", "dPFR_long",
        "dParticipation_short", "dParticipation_long",
        "dLLR_short", "dLLR_long",
    ),
) -> dict[str, dict[str, float]]:
    """|Pearson r| of each velocity column against the existing derivative columns.

    Used by the pilot to decide whether a velocity column is genuinely new
    information or a restatement of a derivative the matrix already carries.
    """
    out: dict[str, dict[str, float]] = {}
    present = [c for c in against if c in feature_names]
    for j, vname in enumerate(velocity_names):
        v = V[:, j]
        row: dict[str, float] = {}
        for c in present:
            u = X[:, feature_names.index(c)]
            if v.std() < 1e-12 or u.std() < 1e-12:
                row[c] = 0.0
            else:
                row[c] = float(abs(np.corrcoef(v, u)[0, 1]))
        out[vname] = row
    return out
