"""Unit tests for simulation data generators."""
from __future__ import annotations

import numpy as np
import pytest

from deepmix.sim._utils import make_confounders_and_exposures, toeplitz_cov, standardize
from deepmix.sim.s1 import simulate_s1_linear_additive
from deepmix.sim.s4 import simulate_s4_nonlinear_with_interactions


class TestToeplitzCov:
    def test_shape(self):
        S = toeplitz_cov(5, 0.3)
        assert S.shape == (5, 5)

    def test_symmetric(self):
        S = toeplitz_cov(4, 0.5)
        np.testing.assert_allclose(S, S.T, atol=1e-15)

    def test_diagonal_ones(self):
        S = toeplitz_cov(6, 0.3)
        np.testing.assert_allclose(np.diag(S), 1.0, atol=1e-15)

    def test_positive_definite(self):
        S = toeplitz_cov(5, 0.5)
        eigvals = np.linalg.eigvalsh(S)
        assert np.all(eigvals > 0)

    def test_invalid_rho(self):
        with pytest.raises(ValueError):
            toeplitz_cov(5, 1.0)
        with pytest.raises(ValueError):
            toeplitz_cov(5, -1.0)


class TestStandardize:
    def test_mean_zero_std_one(self):
        X = np.random.randn(100, 5) * 3 + 10
        Z = standardize(X)
        np.testing.assert_allclose(Z.mean(axis=0), 0.0, atol=1e-10)
        np.testing.assert_allclose(Z.std(axis=0), 1.0, atol=1e-5)


class TestMakeConfoundersAndExposures:
    def test_shapes_no_confounders(self):
        X, C, rng = make_confounders_and_exposures(n=100, p=5, k=0, seed=0, rho=0.3)
        assert X.shape == (100, 5)
        assert C.shape == (100, 0)

    def test_shapes_with_confounders(self):
        X, C, rng = make_confounders_and_exposures(n=100, p=5, k=3, seed=0, rho=0.3)
        assert X.shape == (100, 5)
        assert C.shape == (100, 3)

    def test_standardized(self):
        X, C, _ = make_confounders_and_exposures(n=200, p=4, k=2, seed=42, rho=0.3)
        np.testing.assert_allclose(X.mean(axis=0), 0.0, atol=1e-10)
        np.testing.assert_allclose(X.std(axis=0), 1.0, atol=1e-5)

    def test_small_n_raises(self):
        with pytest.raises(ValueError):
            make_confounders_and_exposures(n=5, p=3, k=0, seed=0, rho=0.3)


class TestS1Simulation:
    def test_keys(self):
        data = simulate_s1_linear_additive(n=100, p=5, k=2, seed=0)
        assert "train" in data and "test" in data and "truth" in data
        assert "X" in data["train"] and "C" in data["train"] and "y" in data["train"]

    def test_shapes(self):
        data = simulate_s1_linear_additive(n=100, p=5, k=2, seed=0)
        n_tr = data["train"]["X"].shape[0]
        n_te = data["test"]["X"].shape[0]
        assert n_tr + n_te == 100
        assert data["train"]["X"].shape[1] == 5
        assert data["train"]["C"].shape[1] == 2

    def test_truth_betas_positive(self):
        data = simulate_s1_linear_additive(n=100, p=5, k=2, seed=0)
        assert np.all(data["truth"]["beta_exposures"] > 0)

    def test_reproducible(self):
        d1 = simulate_s1_linear_additive(n=50, p=3, k=1, seed=42)
        d2 = simulate_s1_linear_additive(n=50, p=3, k=1, seed=42)
        np.testing.assert_array_equal(d1["train"]["y"], d2["train"]["y"])


class TestS4Simulation:
    def test_keys(self):
        data = simulate_s4_nonlinear_with_interactions(n=100, p=5, k=2, seed=0, n_interactions=2)
        assert "train" in data and "test" in data and "truth" in data
        assert "interaction_pairs" in data["truth"]
        assert "interaction_theta" in data["truth"]

    def test_interaction_pairs_count(self):
        data = simulate_s4_nonlinear_with_interactions(n=100, p=5, k=2, seed=0, n_interactions=3)
        assert len(data["truth"]["interaction_pairs"]) == 3
        assert len(data["truth"]["interaction_theta"]) == 3

    def test_too_many_interactions_raises(self):
        max_pairs = 3 * 2 // 2  # p=3, C(3,2)=3
        with pytest.raises(ValueError):
            simulate_s4_nonlinear_with_interactions(n=100, p=3, k=0, seed=0, n_interactions=max_pairs + 1)

    def test_shapes(self):
        data = simulate_s4_nonlinear_with_interactions(n=200, p=8, k=3, seed=0, n_interactions=4)
        n_tr = data["train"]["X"].shape[0]
        n_te = data["test"]["X"].shape[0]
        assert n_tr + n_te == 200
        assert data["train"]["X"].shape[1] == 8
