"""Tests for the permutation significance test."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.utils._testing import assert_allclose

from scikit_opls import OPLS, OPLSDA
from scikit_opls.validation import (
    _safe_r2_score,
    permutation_test,
)

from ._data import make_regression_data as _regression_data


def test_permutation_test_detects_real_signal():
    X, y = _regression_data(seed=5)
    result = permutation_test(
        OPLS(n_components=1, n_orthogonal=2),
        X,
        y,
        n_permutations=15,
        random_state=0,
    )
    assert result.permuted_q2.shape == (15,)
    assert result.permuted_r2y.shape == (15,)
    # Real model should beat almost all permutations.
    assert result.q2 > float(np.mean(result.permuted_q2))
    assert result.q2_p_value < 0.2


def test_permutation_pvalues_in_unit_interval():
    X, y = _regression_data(seed=6)
    result = permutation_test(
        OPLS(n_orthogonal=1), X, y, n_permutations=10, random_state=1
    )
    assert 0.0 < result.r2y_p_value <= 1.0
    assert 0.0 < result.q2_p_value <= 1.0


def test_permutation_nan_metric_yields_nan_pvalue(monkeypatch):
    import scikit_opls.validation as val

    # Force an undefined Q2; the p-value must be NaN, not falsely significant.
    monkeypatch.setattr(val, "_cross_val_q2", lambda *a, **k: np.nan)
    X, y = _regression_data(seed=6)
    result = permutation_test(OPLS(n_orthogonal=1), X, y, n_permutations=5)
    assert np.isnan(result.q2_p_value)
    assert not np.isnan(result.r2y_p_value)  # R2Y still defined


@pytest.mark.parametrize("bad", [0, True])
def test_permutation_test_rejects_bad_n_permutations(bad):
    X, y = _regression_data(seed=11)
    with pytest.raises((ValueError, TypeError)):
        permutation_test(OPLS(n_orthogonal=1), X, y, n_permutations=bad)


def test_permutation_test_mismatched_lengths_raise():
    X, y = _regression_data(seed=8)
    with pytest.raises(ValueError):
        permutation_test(OPLS(n_orthogonal=1), X, y[:-1])


def test_permutation_test_accepts_single_column_y():
    X, y = _regression_data(seed=8)
    result = permutation_test(
        OPLS(n_orthogonal=1),
        X,
        y.reshape(-1, 1),
        n_permutations=5,
        random_state=0,
    )
    assert result.r2y is not None


def test_permutation_test_rejects_multioutput_y():
    X, y = _regression_data(seed=8)
    Y = np.column_stack([y, y])
    with pytest.raises(ValueError, match="univariate response|multi-output"):
        permutation_test(OPLS(n_orthogonal=1), X, Y, n_permutations=5, random_state=0)


def test_permutation_test_n_jobs_is_reproducible():
    """Parallel execution must match serial: permutations are drawn up front."""
    X, y = _regression_data(seed=9)
    kw = dict(n_permutations=8, random_state=3)
    serial = permutation_test(OPLS(n_orthogonal=1), X, y, n_jobs=1, **kw)
    parallel = permutation_test(OPLS(n_orthogonal=1), X, y, n_jobs=2, **kw)
    assert_allclose(serial.permuted_q2, parallel.permuted_q2)
    assert_allclose(serial.permuted_r2y, parallel.permuted_r2y)


def test_permutation_test_non_regression_estimator_raises():
    X, y = _regression_data(seed=10)
    labels = np.where(y > 0.0, "hi", "lo")
    # OPLSDA is a classifier, raising a clean TypeError immediately
    with pytest.raises(TypeError, match="classifiers like OPLSDA are not supported"):
        permutation_test(OPLSDA(), X, labels)


@pytest.mark.parametrize(
    ("X", "y"),
    [
        (np.ones((1, 3)), np.array([1.0])),
        (np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([0.0, 1.0])),
    ],
)
def test_permutation_test_requires_at_least_three_samples(X, y):
    with pytest.raises(ValueError, match="at least 3 samples"):
        permutation_test(OPLS(), X, y, n_permutations=1)


def test_permutation_test_rejects_nonfinite_y():
    X, y = _regression_data()
    y = y.copy()
    y[0] = np.nan

    with pytest.raises(ValueError, match="y must contain only finite values"):
        permutation_test(OPLS(), X, y, n_permutations=1)


def test_permutation_test_search_refit_false_raises_clear_error():
    from sklearn.model_selection import GridSearchCV

    X, y = _regression_data()
    search = GridSearchCV(
        OPLS(),
        {"n_orthogonal": [0, 1]},
        cv=3,
        refit=False,
    )

    with pytest.raises(TypeError, match="refit=True"):
        permutation_test(search, X, y, n_permutations=1)


def test_safe_r2_score_flattens_and_validates_shape():
    assert _safe_r2_score(np.array([1.0, 2.0]), np.array([[1.0], [2.0]])) == 1.0

    with pytest.raises(ValueError, match="same flattened shape"):
        _safe_r2_score(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))


def test_safe_r2_score_constant_target_returns_nan():
    assert np.isnan(_safe_r2_score(np.ones(5), np.arange(5.0)))


def test_permutation_test_grid_search():
    from sklearn.model_selection import GridSearchCV

    X, y = _regression_data(seed=12)
    # Wrap OPLS in GridSearchCV
    gs = GridSearchCV(OPLS(), {"n_orthogonal": [0, 1]}, cv=3)
    result = permutation_test(gs, X, y, n_permutations=5, random_state=42)
    assert result.r2y > 0.0
    assert result.permuted_r2y.shape == (5,)


def test_permutation_test_randomized_search():
    from sklearn.model_selection import RandomizedSearchCV

    X, y = _regression_data(seed=13)
    search = RandomizedSearchCV(
        OPLS(),
        {"n_orthogonal": [0, 1, 2]},
        n_iter=2,
        cv=3,
        random_state=0,
    )

    result = permutation_test(search, X, y, n_permutations=5, random_state=42)

    assert result.r2y > 0.0
    assert result.permuted_r2y.shape == (5,)
    assert result.permuted_q2.shape == (5,)


def test_permutation_test_accepts_one_shot_cv_iterable():
    from sklearn.model_selection import KFold

    X, y = _regression_data(seed=14)
    splits = KFold(n_splits=3).split(X, y)

    result = permutation_test(
        OPLS(n_orthogonal=1),
        X,
        y,
        n_permutations=5,
        cv=splits,
        random_state=42,
    )

    assert result.permuted_q2.shape == (5,)


def test_permutation_test_cv_defaults_small_dataset():
    # Only 4 samples, default cv=5 would fail, but
    # min(5, len(y)) defaults to 4 and works
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4, 5))
    y = rng.normal(size=4)
    # Ensure it runs without ValueError from check_cv splits > samples
    result = permutation_test(
        OPLS(n_orthogonal=0), X, y, n_permutations=3, random_state=42
    )
    assert result.permuted_q2.shape == (3,)


def test_permutation_test_bare_pipeline_raises():
    # Unlike plotting displays, permutation_test intentionally does not unwrap
    # pipelines; it needs a direct OPLS-like regressor or search wrapper exposing r2y_.
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = _regression_data(seed=42)
    pipe = Pipeline([("scale", StandardScaler()), ("opls", OPLS(n_orthogonal=0))])
    with pytest.raises(TypeError, match="OPLS-like regression estimator exposing r2y_"):
        permutation_test(pipe, X, y, n_permutations=3)


def test_permutation_test_classifier_wrapped_raises():
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import Pipeline

    X, y = _regression_data(seed=42)
    # 1. Pipeline containing a classifier
    pipe = Pipeline([("clf", OPLSDA())])
    with pytest.raises(TypeError, match="classifiers like OPLSDA are not supported"):
        permutation_test(pipe, X, y)

    # 2. GridSearchCV wrapping a classifier pipeline
    gs = GridSearchCV(pipe, {"clf__n_components": [1]})
    with pytest.raises(TypeError, match="classifiers like OPLSDA are not supported"):
        permutation_test(gs, X, y)


def test_permutation_test_accepts_numpy_generator_and_rejects_bool():
    X, y = _regression_data(seed=21)
    res_a = permutation_test(
        OPLS(n_orthogonal=1),
        X,
        y,
        n_permutations=5,
        random_state=np.random.default_rng(7),
    )
    res_b = permutation_test(
        OPLS(n_orthogonal=1),
        X,
        y,
        n_permutations=5,
        random_state=np.random.default_rng(7),
    )
    assert_allclose(res_a.permuted_r2y, res_b.permuted_r2y)
    assert_allclose(res_a.permuted_q2, res_b.permuted_q2)

    with pytest.raises(TypeError, match="not bool"):
        permutation_test(OPLS(), X, y, n_permutations=2, random_state=True)


def test_permutation_test_imbalanced_binary_degenerate_fold_error_score():
    """Permutations that land all positive labels in a single CV test fold yield
    NaN Q2 by default without aborting the permutation run, and raise when asked."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(15, 4))
    # Two 1s in 15 samples with KFold(5): whenever both 1s fall in the same
    # 3-sample test fold, that fold's training y is all zeros (constant).
    y = np.array([1.0, 0.0, 0.0, 0.0, 1.0] + [0.0] * 10)
    X[:, 0] += 3.0 * y

    res_nan = permutation_test(
        OPLS(n_orthogonal=0), X, y, n_permutations=40, cv=5, random_state=0
    )
    assert np.any(np.isnan(res_nan.permuted_q2))
    assert 0.0 < res_nan.q2_p_value <= 1.0

    res_zero = permutation_test(
        OPLS(n_orthogonal=0),
        X,
        y,
        n_permutations=40,
        cv=5,
        random_state=0,
        error_score=0.0,
    )
    assert np.all(np.isfinite(res_zero.permuted_q2))

    with pytest.raises(ValueError, match="non-constant target"):
        permutation_test(
            OPLS(n_orthogonal=0),
            X,
            y,
            n_permutations=40,
            cv=5,
            random_state=0,
            error_score="raise",
        )

    with pytest.raises(ValueError, match="error_score"):
        permutation_test(OPLS(), X, y, n_permutations=2, error_score="bad")


def test_empirical_p_value_excludes_nan_permutations():
    from scikit_opls.validation import _empirical_p_value

    # 3 valid null draws (one >= observed), plus 7 NaNs -> (1 + 1) / (3 + 1) = 0.5
    perm = np.array([0.1, 0.8, -0.2] + [np.nan] * 7)
    assert _empirical_p_value(0.5, perm) == pytest.approx(0.5)
    # All-NaN null draws must return NaN, not 1 / (N + 1).
    assert np.isnan(_empirical_p_value(0.5, np.full(10, np.nan)))


def test_permutation_test_rejects_shuffle_split_cv():
    from typing import Any, cast

    from sklearn.model_selection import ShuffleSplit

    X, y = _regression_data(seed=22)
    with pytest.raises(ValueError, match="partition cross-validator"):
        permutation_test(
            OPLS(n_orthogonal=0),
            X,
            y,
            n_permutations=2,
            cv=cast(Any, ShuffleSplit(n_splits=3, random_state=0)),
        )


def test_permutation_test_rejects_o2pls():
    from sklearn.model_selection import GridSearchCV

    from scikit_opls import O2PLS

    X, y = _regression_data(seed=23)
    with pytest.raises(TypeError, match="does not support O2PLS"):
        permutation_test(O2PLS(n_components=1), X, y, n_permutations=2)

    gs = GridSearchCV(O2PLS(n_components=1), {"n_x_orthogonal": [0, 1]}, cv=3)
    with pytest.raises(TypeError, match="does not support O2PLS"):
        permutation_test(gs, X, y, n_permutations=2)


@pytest.mark.parametrize("bad_error_score", [np.inf, -np.inf])
def test_permutation_test_rejects_infinite_error_score(bad_error_score):
    X, y = _regression_data(seed=24)
    with pytest.raises(ValueError, match="error_score"):
        permutation_test(
            OPLS(n_orthogonal=0),
            X,
            y,
            n_permutations=2,
            error_score=bad_error_score,
        )
