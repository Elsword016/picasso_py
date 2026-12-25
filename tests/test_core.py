"""Unit and integration tests for picasso_py.core (N-channel PICASSO)."""

from __future__ import annotations

import numpy as np
import pytest

from picasso_py.core import (
    apply_unmixing_matrix,
    estimate_alpha,
    picasso_unmix,
)


def _make_synthetic_fluorophores(
    n_channels: int,
    height: int = 128,
    width: int = 128,
    seed: int = 0,
) -> np.ndarray:
    """Create N spatially sparse, non-negative synthetic fluorescence structures."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    pure = np.zeros((n_channels, height, width), dtype=np.float64)

    for c in range(n_channels):
        n_spots = 25
        for _ in range(n_spots):
            cy = rng.uniform(6, height - 6)
            cx = rng.uniform(6, width - 6)
            sigma = rng.uniform(2.5, 6.0)
            amp = rng.uniform(0.5, 1.5)
            pure[c] += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma**2))
        # Keep sparse background near zero like real fluorescence microscopy
        pure[c] = np.where(pure[c] > 0.15, pure[c], 0.0)
        pure[c] /= pure[c].max()

    return pure


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    af = a.ravel() - a.mean()
    bf = b.ravel() - b.mean()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf)))


@pytest.mark.parametrize("n_channels", [2, 3, 4, 5])
def test_picasso_unmix_general_n_channels(n_channels: int) -> None:
    pure = _make_synthetic_fluorophores(n_channels, height=128, width=128, seed=10 + n_channels)

    # Construct diagonally dominant spectral mixing matrix with realistic spillover
    mixing = np.eye(n_channels, dtype=np.float64)
    for i in range(n_channels):
        if i + 1 < n_channels:
            mixing[i, i + 1] = 0.35
        if i - 1 >= 0:
            mixing[i, i - 1] = 0.20

    mixed_cf = (mixing @ pure.reshape(n_channels, -1)).reshape(n_channels, 128, 128)
    mixed = np.moveaxis(mixed_cf, 0, -1).astype(np.float32)

    res = picasso_unmix(
        mixed,
        bin_factor=2,
        q_n=32,
        max_iter=100,
        step_size=0.25,
        update_mode="simultaneous",
        channel_axis=-1,
        track_mi=True,
    )

    assert res.unmixed.shape == (128, 128, n_channels)
    assert res.unmixed.dtype == np.float32
    assert res.unmixed.min() >= 0.0
    assert res.unmixing_matrix.shape == (n_channels, n_channels)
    assert res.log.step_matrices.shape == (100, n_channels, n_channels)
    assert res.log.pairwise_mi is not None
    assert res.log.pairwise_mi.shape == (101, n_channels, n_channels)

    # Off-diagonal mutual information must drop substantially toward the pure MI floor
    off_diag = ~np.eye(n_channels, dtype=bool)
    mi_before = res.log.pairwise_mi[0][off_diag].mean()
    mi_after = res.log.pairwise_mi[-1][off_diag].mean()
    assert mi_after < 0.55 * mi_before

    # Each recovered channel must closely match the true unmixed fluorophore
    for c in range(n_channels):
        corr_before = _pearson_r(mixed[:, :, c], pure[c])
        corr_after = _pearson_r(res.unmixed[:, :, c], pure[c])
        assert corr_after > corr_before
        assert corr_after > 0.96


def test_channel_axis_invariance() -> None:
    pure = _make_synthetic_fluorophores(3, height=64, width=64, seed=5)
    mixing = np.array([[1.0, 0.3, 0.0], [0.2, 1.0, 0.25], [0.0, 0.15, 1.0]])
    mixed_cf = (mixing @ pure.reshape(3, -1)).reshape(3, 64, 64).astype(np.float32)
    mixed_cl = np.moveaxis(mixed_cf, 0, -1)

    res_cl = picasso_unmix(mixed_cl, bin_factor=4, max_iter=15, channel_axis=-1)
    res_cf = picasso_unmix(mixed_cf, bin_factor=4, max_iter=15, channel_axis=0)

    np.testing.assert_allclose(np.moveaxis(res_cf.unmixed, 0, -1), res_cl.unmixed, atol=1e-6)
    np.testing.assert_allclose(res_cf.unmixing_matrix, res_cl.unmixing_matrix, atol=1e-12)


def test_simultaneous_umm_consistency_without_periodic_clamp() -> None:
    pure = _make_synthetic_fluorophores(3, height=64, width=64, seed=21)
    mixing = np.array([[1.0, 0.25, 0.1], [0.15, 1.0, 0.2], [0.05, 0.2, 1.0]])
    mixed = np.moveaxis((mixing @ pure.reshape(3, -1)).reshape(3, 64, 64), 0, -1).astype(np.float32)

    res = picasso_unmix(
        mixed,
        bin_factor=4,
        max_iter=12,
        clamp_interval=None,
        update_mode="simultaneous",
        channel_axis=-1,
    )
    reapplied = apply_unmixing_matrix(
        mixed,
        res.unmixing_matrix,
        clamp_nonnegative=True,
        channel_axis=-1,
    )
    np.testing.assert_allclose(reapplied, res.unmixed, rtol=1e-5, atol=1e-6)


def test_sequential_mode_matches_matlab_in_place_update() -> None:
    pure = _make_synthetic_fluorophores(3, height=64, width=64, seed=31)
    mixing = np.array([[1.0, 0.3, 0.0], [0.2, 1.0, 0.3], [0.0, 0.2, 1.0]])
    mixed = np.moveaxis((mixing @ pure.reshape(3, -1)).reshape(3, 64, 64), 0, -1).astype(np.float32)

    res = picasso_unmix(
        mixed,
        bin_factor=4,
        max_iter=5,
        step_size=0.2,
        clamp_interval=None,
        update_mode="sequential",
        channel_axis=-1,
    )
    # Manually replay the recorded cUMM step matrices sequentially in-place
    v1 = mixed[:, :, 0].astype(np.float64).copy()
    v2 = mixed[:, :, 1].astype(np.float64).copy()
    v3 = mixed[:, :, 2].astype(np.float64).copy()
    for it in range(5):
        c = res.log.step_matrices[it]
        v1 = c[0, 0] * v1 + c[0, 1] * v2 + c[0, 2] * v3
        v2 = c[1, 0] * v1 + c[1, 1] * v2 + c[1, 2] * v3
        v3 = c[2, 0] * v1 + c[2, 1] * v2 + c[2, 2] * v3

    expected = np.stack([np.maximum(v1, 0.0), np.maximum(v2, 0.0), np.maximum(v3, 0.0)], axis=-1).astype(np.float32)
    np.testing.assert_allclose(res.unmixed, expected, rtol=1e-6, atol=1e-6)


def test_directed_pairs_subset_and_callback_and_early_stop() -> None:
    pure = _make_synthetic_fluorophores(3, height=64, width=64, seed=41)
    mixing = np.array([[1.0, 0.4, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    mixed = np.moveaxis((mixing @ pure.reshape(3, -1)).reshape(3, 64, 64), 0, -1).astype(np.float32)

    seen_iters: list[int] = []

    def _cb(it: int, monitor: np.ndarray, c_umm: np.ndarray) -> None:
        seen_iters.append(it)
        assert monitor.shape == (3, 64, 64)
        assert c_umm.shape == (3, 3)

    res = picasso_unmix(
        mixed,
        bin_factor=4,
        max_iter=40,
        pairs=[(0, 1)],
        tol=1e-3,
        callback=_cb,
    )
    assert len(seen_iters) == res.log.iterations
    # Only entry (0, 1) should be non-zero off-diagonal
    assert res.unmixing_matrix[0, 1] < -0.1
    assert res.unmixing_matrix[1, 0] == 0.0
    assert res.unmixing_matrix[2, 0] == 0.0
    assert res.unmixing_matrix[2, 1] == 0.0
    assert res.unmixing_matrix[0, 2] == 0.0
    assert res.unmixing_matrix[1, 2] == 0.0


def test_estimate_alpha_recovers_positive_spillover_and_handles_zero_channel() -> None:
    pure = _make_synthetic_fluorophores(2, height=128, width=128, seed=77)
    u1 = pure[0] + 0.35 * pure[1]
    u2 = pure[1]

    alpha = estimate_alpha(u1, u2, bin_factor=2, q_n=32)
    assert 0.0 < alpha <= 0.5

    # Verify progressive estimation moves u1 toward the true spillover coefficient
    cur = u1.copy()
    total_alpha = 0.0
    for _ in range(40):
        step = 0.25 * estimate_alpha(cur, u2, bin_factor=2, q_n=32)
        cur = cur - step * u2
        total_alpha += step
    assert 0.30 < total_alpha < 0.40

    assert estimate_alpha(np.zeros((32, 32)), u2[:32, :32], bin_factor=4) == 0.0


def test_validation_errors() -> None:
    dummy = np.ones((32, 32, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="3D"):
        picasso_unmix(np.ones((32, 32)))
    with pytest.raises(ValueError, match="at least 2"):
        picasso_unmix(np.ones((32, 32, 1)))
    with pytest.raises(ValueError, match="update_mode"):
        picasso_unmix(dummy, update_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Self-pair"):
        picasso_unmix(dummy, pairs=[(0, 0)])
    with pytest.raises(ValueError, match="out of range"):
        picasso_unmix(dummy, pairs=[(0, 5)])
    with pytest.raises(ValueError, match="bin_factor"):
        picasso_unmix(dummy, bin_factor=64)


def test_verbose_progress_bar_and_fallback() -> None:
    from picasso_py._progress import _FallbackProgress

    pure = _make_synthetic_fluorophores(2, height=64, width=64, seed=91)
    mixed = np.moveaxis(
        (np.array([[1.0, 0.3], [0.2, 1.0]]) @ pure.reshape(2, -1)).reshape(2, 64, 64),
        0,
        -1,
    ).astype(np.float32)

    res = picasso_unmix(mixed, bin_factor=4, max_iter=5, verbose=True)
    assert res.log.iterations == 5

    out = apply_unmixing_matrix(mixed, res.unmixing_matrix, progress=True, chunk_voxels=1024)
    assert out.shape == mixed.shape

    with _FallbackProgress(total=4, desc="Test", unit="it") as fb:
        for i in range(4):
            fb.set_postfix(mi=0.5 / (i + 1))
            fb.update(1)

