"""Unit tests for baseline models: OLS, qgcomp, WQS."""
from __future__ import annotations

import numpy as np
import pytest

from deepmix.baselines.ols import OlsResult, fit_ols
from deepmix.baselines.qgcomp import QgcompResult, fit_qgcomp
from deepmix.baselines.wqs import WqsResult, fit_wqs


# ---------------------------------------------------------------------------
# OLS
# ---------------------------------------------------------------------------
class TestOLS:
    def test_fit_predict_shape(self):
        X = np.random.randn(50, 3)
        y = X @ np.array([1.0, 2.0, 3.0]) + 0.5
        result = fit_ols(X, y)
        assert isinstance(result, OlsResult)
        assert result.coef.shape == (3,)
        pred = result.predict(X)
        assert pred.shape == (50,)

    def test_recovery_noiseless(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(200, 3))
        beta = np.array([1.0, -2.0, 0.5])
        y = X @ beta + 3.0
        result = fit_ols(X, y)
        np.testing.assert_allclose(result.coef, beta, atol=1e-6)
        np.testing.assert_allclose(result.intercept, 3.0, atol=1e-6)

    def test_weighted(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(50, 2))
        y = X @ np.array([1.0, -1.0]) + rng.normal(size=50) * 0.1
        w = np.ones(50)
        result = fit_ols(X, y, sample_weight=w)
        assert result.coef.shape == (2,)

    def test_mismatch_raises(self):
        with pytest.raises(ValueError):
            fit_ols(np.random.randn(10, 3), np.random.randn(5))

    def test_weight_mismatch_raises(self):
        with pytest.raises(ValueError):
            fit_ols(np.random.randn(10, 3), np.random.randn(10), sample_weight=np.ones(5))


# ---------------------------------------------------------------------------
# qgcomp
# ---------------------------------------------------------------------------
class TestQgcomp:
    def test_fit_predict(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(100, 4))
        y = X @ np.array([1.0, 0.5, -0.5, 0.0]) + rng.normal(size=100) * 0.5
        result = fit_qgcomp(X_train=X, C_train=None, y_train=y, q=4)
        assert isinstance(result, QgcompResult)
        assert result.beta_exposures.shape == (4,)
        pred = result.predict(X)
        assert pred.shape == (100,)

    def test_psi_is_sum_of_betas(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(100, 3))
        y = X @ np.array([1.0, 2.0, 3.0]) + rng.normal(size=100) * 0.1
        result = fit_qgcomp(X_train=X, C_train=None, y_train=y, q=4)
        np.testing.assert_allclose(result.psi, result.beta_exposures.sum(), atol=1e-10)

    def test_weights_sum_to_one(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(100, 3))
        y = X @ np.array([2.0, 1.0, 0.5]) + rng.normal(size=100) * 0.1
        result = fit_qgcomp(X_train=X, C_train=None, y_train=y, q=4)
        if abs(result.psi) > 1e-6:
            np.testing.assert_allclose(np.abs(result.weights).sum(), 1.0, atol=0.3)

    def test_with_confounders(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(100, 3))
        C = rng.normal(size=(100, 2))
        y = X @ np.array([1.0, 0.5, -0.3]) + C @ np.array([0.5, -0.5]) + rng.normal(size=100) * 0.1
        result = fit_qgcomp(X_train=X, C_train=C, y_train=y, q=4)
        assert result.beta_confounders.shape == (2,)
        pred = result.predict(X, C)
        assert pred.shape == (100,)


# ---------------------------------------------------------------------------
# WQS
# ---------------------------------------------------------------------------
class TestWQS:
    def test_fit_predict(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(100, 4))
        y = X @ np.array([1.0, 0.5, 0.3, 0.0]) + rng.normal(size=100) * 0.5
        result = fit_wqs(X_train=X, C_train=None, y_train=y, q=4)
        assert isinstance(result, WqsResult)
        assert result.weights.shape == (4,)
        pred = result.predict(X)
        assert pred.shape == (100,)

    def test_weights_sum_to_one(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(100, 4))
        y = X @ np.array([1.0, 0.5, 0.3, 0.1]) + rng.normal(size=100) * 0.3
        result = fit_wqs(X_train=X, C_train=None, y_train=y, q=4)
        np.testing.assert_allclose(result.weights.sum(), 1.0, atol=1e-10)

    def test_weights_nonneg(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(100, 3))
        y = X @ np.array([1.0, 0.5, 0.3]) + rng.normal(size=100) * 0.3
        result = fit_wqs(X_train=X, C_train=None, y_train=y, q=4)
        assert np.all(result.weights >= 0.0)

    def test_direction_auto(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(100, 3))
        y = X @ np.array([1.0, 0.5, 0.3]) + rng.normal(size=100) * 0.3
        result = fit_wqs(X_train=X, C_train=None, y_train=y, q=4, direction="auto")
        assert result.direction in ("positive", "negative")

    def test_direction_positive(self):
        result = fit_wqs(
            X_train=np.random.randn(50, 3),
            C_train=None,
            y_train=np.random.randn(50),
            q=4,
            direction="positive",
        )
        assert result.direction == "positive"

    def test_invalid_direction_raises(self):
        with pytest.raises(ValueError):
            fit_wqs(
                X_train=np.random.randn(50, 3),
                C_train=None,
                y_train=np.random.randn(50),
                direction="invalid",
            )

    def test_with_confounders(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(80, 3))
        C = rng.normal(size=(80, 2))
        y = X @ np.array([1.0, 0.5, 0.3]) + C @ np.array([0.5, -0.5]) + rng.normal(size=80) * 0.3
        result = fit_wqs(X_train=X, C_train=C, y_train=y, q=4)
        assert result.beta_confounders.shape == (2,)
        pred = result.predict(X, C)
        assert pred.shape == (80,)

    def test_beta_exposures_property(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(80, 3))
        y = X @ np.array([1.0, 0.5, 0.3]) + rng.normal(size=80) * 0.3
        result = fit_wqs(X_train=X, C_train=None, y_train=y, q=4)
        expected = result.psi * result.weights
        np.testing.assert_allclose(result.beta_exposures, expected, atol=1e-10)
