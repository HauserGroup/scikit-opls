"""Core O2PLS math invariants."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils._testing import assert_allclose

from scikit_opls._o2pls_core import (
    _cross_cov_svd_x_to_y,
    _effective_rank,
    _extract_one_orthogonal_component,
    _lstsq_map,
    _replay_orthogonal_filter,
    o2pls_fit,
)


def _make_o2pls_blocks(
    n_samples=90,
    n_x_features=9,
    n_y_features=7,
    n_joint=2,
    n_x_orthogonal=1,
    n_y_orthogonal=1,
    noise=1e-4,
    seed=0,
):
    rng = np.random.default_rng(seed)
    latent_raw = rng.normal(size=(n_samples, n_joint + n_x_orthogonal + n_y_orthogonal))
    latent, _ = np.linalg.qr(latent_raw)
    joint_scales = np.linspace(5.0, 2.0, n_joint)
    Z = latent[:, :n_joint] * joint_scales
    Ox = latent[:, n_joint : n_joint + n_x_orthogonal] * 4.0
    Oy = latent[:, n_joint + n_x_orthogonal :] * 3.0

    x_loadings, _ = np.linalg.qr(
        rng.normal(size=(n_x_features, n_joint + n_x_orthogonal))
    )
    y_loadings, _ = np.linalg.qr(
        rng.normal(size=(n_y_features, n_joint + n_y_orthogonal))
    )
    Px = x_loadings[:, :n_joint]
    Pxo = x_loadings[:, n_joint:]
    Py = y_loadings[:, :n_joint]
    Pyo = y_loadings[:, n_joint:]

    X = Z @ Px.T + Ox @ Pxo.T
    Y = Z @ Py.T + Oy @ Pyo.T
    X += noise * rng.normal(size=X.shape)
    Y += noise * rng.normal(size=Y.shape)
    X -= X.mean(axis=0)
    Y -= Y.mean(axis=0)
    return X, Y, Z, Ox, Oy


def _min_subspace_cosine(A, B):
    assert A.shape[1] == B.shape[1], f"Dimension mismatch: {A.shape[1]} vs {B.shape[1]}"
    QA, _ = np.linalg.qr(A)
    QB, _ = np.linalg.qr(B)
    return float(np.min(np.linalg.svd(QA.T @ QB, compute_uv=False)))


def test_cross_cov_svd_orientation_and_orthonormality():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 5))
    Y = rng.normal(size=(30, 3))

    W, C, s = _cross_cov_svd_x_to_y(X, Y, 3)

    assert W.shape == (5, 3)
    assert C.shape == (3, 3)
    assert s.shape == (3,)
    assert_allclose(W.T @ W, np.eye(3), atol=1e-12)
    assert_allclose(C.T @ C, np.eye(3), atol=1e-12)
    assert_allclose(W @ np.diag(s) @ C.T, X.T @ Y, atol=1e-10)


def test_effective_rank_uses_relative_tolerance():
    s = np.array([10.0, 1.0, 1e-8, 1e-14])
    assert _effective_rank(s, 1e-10) == 3
    assert _effective_rank(s, 1e-8) == 2
    assert _effective_rank(np.array([]), 1e-12) == 0
    assert _effective_rank(np.array([0.0]), 1e-12) == 0


def test_lstsq_map_matches_numpy_lstsq():
    rng = np.random.default_rng(1)
    scores = rng.normal(size=(20, 3))
    block = rng.normal(size=(20, 5))

    expected, *_ = np.linalg.lstsq(scores, block, rcond=None)

    assert_allclose(_lstsq_map(scores, block), expected)


def test_lstsq_map_validates_shapes_and_finite_values():
    scores = np.ones((5, 2))
    block = np.ones((5, 3))

    with pytest.raises(ValueError, match="2D"):
        _lstsq_map(scores[:, 0], block)

    scores_bad = scores.copy()
    scores_bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="scores"):
        _lstsq_map(scores_bad, block)


def test_replay_zero_components_returns_2d_empty_scores():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(12, 4))

    filtered, scores = _replay_orthogonal_filter(X, np.zeros((4, 0)), np.zeros((4, 0)))

    assert_allclose(filtered, X)
    assert scores.shape == (12, 0)


def test_o2pls_fit_replay_reconstructs_training_filters():
    X, Y, *_ = _make_o2pls_blocks(seed=3)
    fit = o2pls_fit(X, Y, 2, 1, 1)

    X_replayed, x_scores = _replay_orthogonal_filter(
        X, fit.x_orthogonal_weights, fit.x_orthogonal_loadings
    )
    Y_replayed, y_scores = _replay_orthogonal_filter(
        Y, fit.y_orthogonal_weights, fit.y_orthogonal_loadings
    )

    assert_allclose(X_replayed, fit.x_filtered, atol=1e-12)
    assert_allclose(Y_replayed, fit.y_filtered, atol=1e-12)
    assert_allclose(x_scores, fit.x_orthogonal_scores, atol=1e-12)
    assert_allclose(y_scores, fit.y_orthogonal_scores, atol=1e-12)


def test_o2pls_fit_reestimates_final_joint_subspace_on_filtered_blocks():
    X, Y, *_ = _make_o2pls_blocks(seed=4)
    fit = o2pls_fit(X, Y, 2, 1, 1)

    W, C, _ = _cross_cov_svd_x_to_y(fit.x_filtered, fit.y_filtered, 2)

    assert_allclose(fit.x_joint_weights @ fit.x_joint_weights.T, W @ W.T, atol=1e-10)
    assert_allclose(fit.y_joint_weights @ fit.y_joint_weights.T, C @ C.T, atol=1e-10)


def test_o2pls_fit_reconstruction_identities():
    X, Y, *_ = _make_o2pls_blocks(seed=5)
    fit = o2pls_fit(X, Y, 2, 1, 1)

    X_reconstructed = (
        fit.x_joint_scores @ fit.x_joint_loadings.T
        + fit.x_orthogonal_scores @ fit.x_orthogonal_loadings.T
        + fit.x_residuals
    )
    Y_reconstructed = (
        fit.y_joint_scores @ fit.y_joint_loadings.T
        + fit.y_orthogonal_scores @ fit.y_orthogonal_loadings.T
        + fit.y_residuals
    )

    assert_allclose(X_reconstructed, X, atol=1e-10)
    assert_allclose(Y_reconstructed, Y, atol=1e-10)


def test_o2pls_fit_recovers_clean_synthetic_subspaces():
    X, Y, Z, Ox, Oy = _make_o2pls_blocks(seed=6, noise=1e-6)
    fit = o2pls_fit(X, Y, 2, 1, 1)

    assert _min_subspace_cosine(Z, fit.x_joint_scores) > 0.98
    assert _min_subspace_cosine(Z, fit.y_joint_scores) > 0.98
    assert _min_subspace_cosine(Ox, fit.x_orthogonal_scores) > 0.95
    assert _min_subspace_cosine(Oy, fit.y_orthogonal_scores) > 0.95


def test_o2pls_fit_warns_and_truncates_unresolvable_orthogonal_components():
    rng = np.random.default_rng(7)
    z = rng.normal(size=(20, 1))
    X = z @ rng.normal(size=(1, 4))
    Y = z @ rng.normal(size=(1, 3))
    X -= X.mean(axis=0)
    Y -= Y.mean(axis=0)

    with pytest.warns(ConvergenceWarning, match="X-orthogonal extraction"):
        fit = o2pls_fit(X, Y, 1, 2, 0)

    assert fit.n_x_orthogonal < 2


def test_o2pls_fit_warns_and_truncates_unresolvable_y_orthogonal_components():
    rng = np.random.default_rng(8)
    z = rng.normal(size=(20, 1))
    X = z @ rng.normal(size=(1, 4))
    Y = z @ rng.normal(size=(1, 3))
    X -= X.mean(axis=0)
    Y -= Y.mean(axis=0)

    with pytest.warns(ConvergenceWarning, match="Y-orthogonal extraction"):
        fit = o2pls_fit(X, Y, 1, 0, 2)

    assert fit.n_y_orthogonal < 2


def test_cross_cov_svd_allows_zero_components():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 5))
    Y = rng.normal(size=(20, 3))
    W, C, s = _cross_cov_svd_x_to_y(X, Y, 0)
    assert W.shape == (5, 0)
    assert C.shape == (3, 0)
    assert s.shape == (3,)


@pytest.mark.parametrize("bad", [True, 1.5])
def test_o2pls_low_level_component_count_validation_representative(bad):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 5))
    Y = rng.normal(size=(10, 3))

    with pytest.raises(TypeError):
        _cross_cov_svd_x_to_y(X, Y, bad)
    with pytest.raises(TypeError):
        o2pls_fit(X, Y, bad, 0, 0)

    # Negative integer values should raise ValueError
    with pytest.raises(ValueError, match="k must be >= 0"):
        _cross_cov_svd_x_to_y(X, Y, -1)
    with pytest.raises(ValueError, match="n_components must be >= 1"):
        o2pls_fit(X, Y, 0, 0, 0)
    with pytest.raises(ValueError, match="n_x_orthogonal must be >= 0"):
        o2pls_fit(X, Y, 1, -1, 0)


def test_o2pls_fit_requires_two_samples():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1, 5))
    Y = rng.normal(size=(1, 3))
    with pytest.raises(ValueError, match="at least 2 samples"):
        o2pls_fit(X, Y, 1, 0, 0)


def test_o2pls_validate_tol_rejects_nonpositive_or_nonfinite():
    """Verify that _validate_tol rejects non-positive or non-finite values."""
    from scikit_opls._o2pls_core import _validate_tol

    for bad in [-0.5, 0.0, np.nan, np.inf]:
        with pytest.raises(ValueError, match="tol"):
            _validate_tol(bad)

    for bad_type in [[1.0], "abc"]:
        with pytest.raises(TypeError, match="tol must be a positive finite float"):
            _validate_tol(bad_type)


def test_lstsq_map_extra_validation():
    """Verify extra validations in _lstsq_map helper."""
    scores = np.ones((5, 2))
    block = np.ones((5, 3))
    # mismatched row counts
    with pytest.raises(ValueError, match="row count"):
        _lstsq_map(scores[1:], block)
    # non-finite block
    block_bad = block.copy()
    block_bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="block must contain only finite values"):
        _lstsq_map(scores, block_bad)


def test_o2pls_fit_preliminary_subspace_has_n_components_columns():
    # Trygg & Wold (2003) step 1 uses exactly A = n_components joint directions
    # before orthogonal filtering. An X-specific component built against that
    # subspace must recover simulated structured noise, and its weight must be
    # orthogonal to the initial joint weights only.
    corr = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        T = rng.normal(size=(60, 2))
        t_noise = rng.normal(size=(60, 1))
        X = (
            T @ rng.normal(size=(2, 8))
            + 2.0 * t_noise @ rng.normal(size=(1, 8))
            + 0.05 * rng.normal(size=(60, 8))
        )
        Y = T @ rng.normal(size=(2, 5)) + 0.05 * rng.normal(size=(60, 5))
        Xs = X - X.mean(axis=0)
        Ys = Y - Y.mean(axis=0)
        fit = o2pls_fit(Xs, Ys, n_components=2, n_x_orthogonal=1, n_y_orthogonal=0)

        W_init, _, _ = _cross_cov_svd_x_to_y(Xs, Ys, 2)
        assert_allclose(W_init.T @ fit.x_orthogonal_weights, 0.0, atol=1e-10)
        corr.append(
            abs(np.corrcoef(fit.x_orthogonal_scores[:, 0], t_noise[:, 0])[0, 1])
        )
    assert np.mean(corr) > 0.95


def _scaled_blocks(n_samples=40, seed=0):
    """Blocks with a joint part plus block-specific orthogonal variation."""
    rng = np.random.default_rng(seed)
    joint = rng.normal(size=(n_samples, 2))
    x_only = rng.normal(size=(n_samples, 2))
    y_only = rng.normal(size=(n_samples, 1))
    X = joint @ rng.normal(size=(2, 8)) + x_only @ rng.normal(size=(2, 8))
    Y = joint @ rng.normal(size=(2, 5)) + y_only @ rng.normal(size=(1, 5))
    return X - X.mean(axis=0), Y - Y.mean(axis=0)


@pytest.mark.parametrize("scale", [1e6, 1e3, 1.0, 1e-2, 1e-4, 1e-8])
def test_o2pls_fit_is_invariant_to_a_global_rescaling(scale):
    """Multiplying both blocks by a constant must not change what is extracted.

    Resolvability was previously judged against ``max(block_ssq, 1.0)``, an
    absolute floor in the units of the data, so the same blocks yielded
    different component counts depending only on how they were scaled.
    """
    X, Y = _scaled_blocks()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        reference = o2pls_fit(X, Y, 1, 3, 3)
        scaled = o2pls_fit(X * scale, Y * scale, 1, 3, 3)

    assert scaled.n_x_orthogonal == reference.n_x_orthogonal
    assert scaled.n_y_orthogonal == reference.n_y_orthogonal
    assert_allclose(scaled.r2x, reference.r2x, atol=1e-12)
    assert_allclose(scaled.r2y, reference.r2y, atol=1e-12)
    assert_allclose(scaled.r2x_ortho, reference.r2x_ortho, atol=1e-12)
    assert_allclose(scaled.r2y_ortho, reference.r2y_ortho, atol=1e-12)


def test_o2pls_fit_orthogonal_counts_respect_the_rank_bound():
    """Requesting far more orthogonal components than the blocks can carry."""
    X, Y = _scaled_blocks()
    with pytest.warns(ConvergenceWarning, match="X-orthogonal extraction"):
        with pytest.warns(ConvergenceWarning, match="Y-orthogonal extraction"):
            fit = o2pls_fit(X, Y, 1, 50, 50)

    assert fit.n_x_orthogonal <= np.linalg.matrix_rank(X)
    assert fit.n_y_orthogonal <= np.linalg.matrix_rank(Y)
    # Every retained component must carry real energy, not denormal residue.
    x_removed = fit.x_orthogonal_scores @ fit.x_orthogonal_loadings.T
    assert np.linalg.norm(x_removed) > 1e-6 * np.linalg.norm(X)


def test_extract_one_orthogonal_component_defaults_reference_to_the_block():
    """A one-shot call with no reference falls back to the block's own energy."""
    X, Y = _scaled_blocks()
    W, _, _ = _cross_cov_svd_x_to_y(X, Y, 1)
    T = X @ W

    implicit = _extract_one_orthogonal_component(X, T, W)
    explicit = _extract_one_orthogonal_component(
        X, T, W, block_ref_ssq=float(np.sum(X**2))
    )
    assert implicit is not None and explicit is not None
    assert_allclose(implicit.weight, explicit.weight, atol=1e-12)


def test_extract_one_orthogonal_component_rejects_invalid_reference():
    X, Y = _scaled_blocks()
    W, _, _ = _cross_cov_svd_x_to_y(X, Y, 1)
    T = X @ W
    with pytest.raises(ValueError, match="block_ref_ssq must be a non-negative"):
        _extract_one_orthogonal_component(X, T, W, block_ref_ssq=-1.0)
    with pytest.raises(ValueError, match="block_ref_ssq must be a non-negative"):
        _extract_one_orthogonal_component(X, T, W, block_ref_ssq=np.nan)


def test_extract_one_orthogonal_component_stops_below_the_reference_floor():
    """A block far below the reference scale carries nothing resolvable."""
    X, Y = _scaled_blocks()
    W, _, _ = _cross_cov_svd_x_to_y(X, Y, 1)
    T = X @ W
    huge_reference = float(np.sum(X**2)) * 1e30
    assert (
        _extract_one_orthogonal_component(X, T, W, block_ref_ssq=huge_reference) is None
    )


def test_cross_cov_svd_wide_qr_matches_dense_svd():
    """When n_samples < min(p, q), thin-QR dual SVD matches dense SVD exactly."""
    from sklearn.utils.extmath import svd_flip

    rng = np.random.default_rng(42)
    X = rng.normal(size=(16, 65))
    Y = rng.normal(size=(16, 45))
    X -= X.mean(axis=0)
    Y -= Y.mean(axis=0)

    W, C, s = _cross_cov_svd_x_to_y(X, Y, 4)

    U_ref, s_ref, Vt_ref = np.linalg.svd(X.T @ Y, full_matrices=False)
    U_ref_k, Vt_ref_k = svd_flip(U_ref[:, :4], Vt_ref[:4, :])
    assert s.shape == (45,)
    assert_allclose(s, s_ref, atol=1e-11)
    assert_allclose(W, U_ref_k, atol=1e-11)
    assert_allclose(C, Vt_ref_k.T, atol=1e-11)


def test_orthogonal_extraction_and_multivariate_predictive_weight_signs_canonical():
    """Leading largest-magnitude entries have deterministic positive signs."""
    from scikit_opls._orthogonal import predictive_weight

    rng = np.random.default_rng(19)
    X = rng.normal(size=(30, 8))
    Y = rng.normal(size=(30, 4))
    X -= X.mean(axis=0)
    Y -= Y.mean(axis=0)

    w = predictive_weight(X, Y)
    assert w[int(np.argmax(np.abs(w)))] > 0.0

    W_init, _, _ = _cross_cov_svd_x_to_y(X, Y, 1)
    comp = _extract_one_orthogonal_component(X, X @ W_init, W_init)
    assert comp is not None
    assert comp.weight[int(np.argmax(np.abs(comp.weight)))] > 0.0
    # Negating both T and W preserves T @ W.T while flipping E.T @ T; svd_flip
    # still selects the identical canonical weight direction.
    comp_flipped = _extract_one_orthogonal_component(X, -(X @ W_init), -W_init)
    assert comp_flipped is not None
    assert_allclose(comp.weight, comp_flipped.weight, atol=1e-12)


def test_o2pls_fit_wide_n_components_gt_n_samples_stays_on_qr_path():
    """n_components > n_samples on wide blocks fails rank check via thin-QR SVD."""
    rng = np.random.default_rng(11)
    X = rng.normal(size=(4, 25))
    Y = rng.normal(size=(4, 20))
    X -= X.mean(axis=0)
    Y -= Y.mean(axis=0)

    with pytest.raises(ValueError, match="exceeds the effective rank"):
        o2pls_fit(X, Y, n_components=5, n_x_orthogonal=0, n_y_orthogonal=0)
