"""Tests for analysis modules (dose-response, overall effect, permutation)."""

import numpy as np
import pytest
import torch

from deepmix import DeepMix
from deepmix.analysis.dose_response import dose_response_single, interaction_surface
from deepmix.analysis.overall_effect import overall_mixture_effect
from deepmix.analysis.permutation import permutation_importance
from deepmix.analysis.weights import get_mixture_weights
from deepmix.data.simulation import simulate_s1_linear
from deepmix.data.preprocessing import lod_impute, log_transform, standardize_exposures
from deepmix.training import DeepMixTrainer


@pytest.fixture(scope="module")
def trained_model():
    """Lightly trained model for analysis tests."""
    p, q, n = 8, 2, 150
    model = DeepMix(p=p, q=q)
    trainer = DeepMixTrainer(
        model, epochs=15, batch_size=32, verbose=False,
        scheduler_kwargs={"lambda_max": 1e-3},
        ema_decay=0.0,
        mixup_alpha=0.0,
    )
    X = np.random.randn(n, p)
    Y = X[:, 0] + X[:, 1] * 0.5 + np.random.randn(n) * 0.5
    C = np.random.randn(n, q)
    trainer.fit(X, Y, C)
    return model, X, Y, C


# ------------------------------------------------------------------
# Mixture weights
# ------------------------------------------------------------------

class TestMixtureWeights:
    def test_basic(self, trained_model):
        model, X, Y, C = trained_model
        mw = get_mixture_weights(model, exposure_names=[f"X{i}" for i in range(model.p)])
        assert mw["gates"].shape == (model.p,)
        assert abs(mw["weights"].sum() - 1.0) < 1e-5  # weights sum to 1

    def test_selected_binary(self, trained_model):
        model, X, Y, C = trained_model
        mw = get_mixture_weights(model)
        assert set(np.unique(mw["selected"])).issubset({0.0, 1.0})


# ------------------------------------------------------------------
# Dose-response
# ------------------------------------------------------------------

class TestDoseResponse:
    def test_single_shapes(self, trained_model):
        model, X, Y, C = trained_model
        model.eval()
        dr = dose_response_single(model, X, exposure_idx=0, C=C, grid_points=20)
        assert dr["exposure_values"].shape == (20,)
        assert dr["y_pred"].shape == (20,)
        assert dr["ci_lower"] is None  # no MC dropout

    def test_mc_dropout(self, trained_model):
        model, X, Y, C = trained_model
        dr = dose_response_single(model, X, exposure_idx=1, C=C, grid_points=15,
                                   n_mc_dropout=5)
        assert dr["ci_lower"] is not None
        assert dr["ci_lower"].shape == (15,)
        assert np.all(dr["ci_lower"] <= dr["y_pred"] + 1e-6)
        assert np.all(dr["y_pred"] <= dr["ci_upper"] + 1e-6)

    def test_interaction_surface(self, trained_model):
        model, X, Y, C = trained_model
        model.eval()
        surf = interaction_surface(model, X, exp_i=0, exp_j=1, grid_size=10)
        assert surf["y_matrix"].shape == (10, 10)
        assert surf["grid_i"].shape == (10,)


# ------------------------------------------------------------------
# Overall mixture effect
# ------------------------------------------------------------------

class TestOverallEffect:
    def test_basic(self, trained_model):
        model, X, Y, C = trained_model
        model.eval()
        oe = overall_mixture_effect(model, X, C=C, n_quantile_steps=5)
        assert oe["delta_y"].shape == (5,)
        assert oe["ci_lower"] is None  # no bootstrap

    def test_bootstrap(self, trained_model):
        model, X, Y, C = trained_model
        model.eval()
        oe = overall_mixture_effect(model, X, C=C, n_quantile_steps=3,
                                     n_bootstrap=10, seed=0)
        assert oe["ci_lower"] is not None
        assert oe["ci_lower"].shape == (3,)


# ------------------------------------------------------------------
# Permutation importance
# ------------------------------------------------------------------

class TestPermutationImportance:
    def test_basic(self, trained_model):
        model, X, Y, C = trained_model
        model.eval()
        pi = permutation_importance(model, X, Y, C=C, n_repeats=3, seed=0)
        assert pi["perm_importance"].shape == (model.p,)
        assert pi["gate_importance"].shape == (model.p,)
        assert -1.0 <= pi["spearman_rho"] <= 1.0


# ------------------------------------------------------------------
# Simulation data
# ------------------------------------------------------------------

class TestSimulation:
    def test_s1_structure(self):
        data = simulate_s1_linear(n=200, p=10, k=3, seed=0)
        assert "train" in data and "test" in data and "truth" in data
        assert data["train"]["X"].shape == (160, 10)
        assert data["test"]["X"].shape == (40, 10)

    def test_all_scenarios(self):
        from deepmix.data import (
            simulate_s2_nonlinear_single,
            simulate_s3_interaction_only,
            simulate_s4_high_dimensional,
            simulate_s5_correlated,
            simulate_s6_binary_outcome,
        )
        for fn, kw in [
            (simulate_s2_nonlinear_single, {}),
            (simulate_s3_interaction_only, {}),
            (simulate_s4_high_dimensional, {"p": 20}),
            (simulate_s5_correlated, {}),
            (simulate_s6_binary_outcome, {}),
        ]:
            data = fn(n=200, seed=0, **kw)
            assert "X" in data["train"]
            y = data["train"]["y"]
            assert y.ndim == 1


# ------------------------------------------------------------------
# Preprocessing
# ------------------------------------------------------------------

class TestPreprocessing:
    def test_lod_impute(self):
        x = np.array([0.05, 0.10, np.nan, 0.30, 0.001])
        result = lod_impute(x, lod=0.07, method="lod_sqrt2")
        assert not np.any(np.isnan(result))
        expected_fill = 0.07 / np.sqrt(2)
        assert abs(result[0] - expected_fill) < 1e-6
        assert abs(result[2] - expected_fill) < 1e-6

    def test_log_transform(self):
        x = np.array([0.5, 1.0, 2.0, 10.0])
        result = log_transform(x)
        assert result.shape == x.shape
        assert np.all(np.isfinite(result))

    def test_standardize(self):
        X = np.random.randn(100, 5)
        Xs = standardize_exposures(X)
        assert abs(Xs.mean(axis=0).max()) < 1e-10
        assert abs(Xs.std(axis=0).max() - 1.0) < 1e-6

    def test_standardize_constant_column(self):
        X = np.random.randn(50, 3)
        X[:, 1] = 5.0  # constant column
        Xs = standardize_exposures(X)
        assert np.all(np.isfinite(Xs))  # should not produce NaN/Inf
