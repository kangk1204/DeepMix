"""Unit tests for causal shift DR estimator."""
from __future__ import annotations

import numpy as np
import pytest

from deepmix.causal.shift_dr import (
    GaussianExposureModel,
    estimate_shift_dr,
    fit_gaussian_exposure_model,
    shift_density_ratio,
)


class TestGaussianExposureModel:
    def test_fit_basic(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(100, 3))
        model = fit_gaussian_exposure_model(X=X, C=None)
        assert model.beta.shape == (1, 3)  # intercept only
        assert model.sigma.shape == (3, 3)
        assert model.sigma_inv.shape == (3, 3)

    def test_fit_with_confounders(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(100, 3))
        C = rng.normal(size=(100, 2))
        model = fit_gaussian_exposure_model(X=X, C=C)
        assert model.beta.shape == (3, 3)  # intercept + 2 confounders

    def test_conditional_mean_shape(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(50, 3))
        C = rng.normal(size=(50, 2))
        model = fit_gaussian_exposure_model(X=X, C=C)
        mu = model.conditional_mean(C)
        assert mu.shape == (50, 3)

    def test_sigma_symmetric(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(100, 4))
        model = fit_gaussian_exposure_model(X=X, C=None)
        np.testing.assert_allclose(model.sigma, model.sigma.T, atol=1e-10)


class TestShiftDensityRatio:
    def test_ratio_shape(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(50, 3))
        model = fit_gaussian_exposure_model(X=X, C=None)
        ratio, diag = shift_density_ratio(model=model, X=X, C=None, delta=0.1)
        assert ratio.shape == (50,)
        assert "ratio_mean" in diag
        assert "ratio_ess" in diag

    def test_zero_shift_gives_ones(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(100, 3))
        model = fit_gaussian_exposure_model(X=X, C=None)
        ratio, _ = shift_density_ratio(model=model, X=X, C=None, delta=0.0)
        np.testing.assert_allclose(ratio, 1.0, atol=1e-6)

    def test_positive_ratio(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(50, 3))
        model = fit_gaussian_exposure_model(X=X, C=None)
        ratio, _ = shift_density_ratio(model=model, X=X, C=None, delta=0.5)
        assert np.all(ratio > 0)


class TestEstimateShiftDR:
    def test_basic_output_keys(self):
        rng = np.random.default_rng(42)
        n = 100
        X = rng.normal(size=(n, 3))
        y = X @ np.array([1.0, 0.5, -0.3]) + rng.normal(size=n) * 0.5
        q_obs = y.copy()
        q_shift = y + 0.1
        result = estimate_shift_dr(
            y=y, X=X, C=None,
            q_obs=q_obs, q_shift=q_shift,
            delta=0.5,
        )
        expected_keys = {
            "plugin_shift_mean", "dr_shift_mean", "observed_mean",
            "plugin_effect", "dr_effect", "dr_shift_se",
            "dr_shift_ci95", "dr_effect_ci95", "ratio_diagnostics",
        }
        assert expected_keys == set(result.keys())

    def test_ci_contains_estimate(self):
        rng = np.random.default_rng(42)
        n = 200
        X = rng.normal(size=(n, 3))
        y = X @ np.array([1.0, 0.5, -0.3]) + rng.normal(size=n) * 0.5
        q_obs = y.copy()
        q_shift = y + 0.2
        result = estimate_shift_dr(
            y=y, X=X, C=None,
            q_obs=q_obs, q_shift=q_shift,
            delta=0.5,
        )
        ci = result["dr_shift_ci95"]
        assert ci[0] <= result["dr_shift_mean"] <= ci[1]

    def test_input_mismatch_raises(self):
        with pytest.raises(ValueError):
            estimate_shift_dr(
                y=np.ones(10), X=np.ones((10, 3)), C=None,
                q_obs=np.ones(5), q_shift=np.ones(10),
                delta=0.5,
            )
