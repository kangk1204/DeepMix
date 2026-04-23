"""Tests for new analysis modules: conformal, pvalues, stability."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from deepmix import DeepMix
from deepmix.analysis.conformal import (
    LocalSplitConformalRegressor,
    SplitConformalRegressor,
    split_conformal_from_ensemble,
)
from deepmix.analysis.pvalues import permutation_pvalues, _benjamini_hochberg
from deepmix.analysis.stability import stability_selection
from deepmix.training.trainer import DeepMixTrainer, fit_ensemble


@pytest.fixture
def tiny_data():
    rng = np.random.default_rng(0)
    n, p, q = 300, 6, 2
    X = rng.normal(size=(n, p)).astype(np.float32)
    C = rng.normal(size=(n, q)).astype(np.float32)
    Y = (0.5 * X[:, 0] - 0.3 * X[:, 1] + 0.2 * X[:, 0] * X[:, 2] + rng.normal(scale=0.5, size=n)).astype(np.float32)
    return X, Y, C


# --------------------------------------------------------------------------
# Split conformal
# --------------------------------------------------------------------------


def test_split_conformal_coverage():
    rng = np.random.default_rng(0)
    n_cal, n_test = 500, 500
    y_cal_true = rng.normal(size=n_cal)
    y_cal_pred = y_cal_true + rng.normal(scale=0.8, size=n_cal)
    y_test_true = rng.normal(size=n_test)
    y_test_pred = y_test_true + rng.normal(scale=0.8, size=n_test)

    cp = SplitConformalRegressor(alpha=0.1).fit(y_cal_true, y_cal_pred)
    lo, hi = cp.interval(y_test_pred)
    cov = np.mean((y_test_true >= lo) & (y_test_true <= hi))
    # Marginal coverage lower bound is 1 - alpha but finite-sample correction
    # gives slightly higher. Tolerance ±5%.
    assert abs(cov - 0.9) < 0.06, f"cov={cov}"


def test_local_conformal_coverage():
    rng = np.random.default_rng(0)
    n = 1000
    y_true = rng.normal(size=n)
    y_pred = y_true + rng.normal(scale=0.8, size=n)
    sigma = np.full(n, 1.0)
    cp = LocalSplitConformalRegressor(alpha=0.1).fit(y_true[:n // 2], y_pred[:n // 2], sigma[:n // 2])
    lo, hi = cp.interval(y_pred[n // 2:], sigma[n // 2:])
    cov = np.mean((y_true[n // 2:] >= lo) & (y_true[n // 2:] <= hi))
    assert cov >= 0.85


# --------------------------------------------------------------------------
# BH
# --------------------------------------------------------------------------


def test_bh_monotone_and_bounded():
    pvals = np.array([0.001, 0.01, 0.03, 0.2, 0.5])
    adj = _benjamini_hochberg(pvals)
    assert np.all(adj <= 1.0)
    assert np.all(adj >= pvals)


# --------------------------------------------------------------------------
# Permutation p-values (smoke test)
# --------------------------------------------------------------------------


def test_permutation_pvalues(tiny_data):
    X, Y, C = tiny_data
    model = DeepMix(p=X.shape[1], q=C.shape[1], d_embed=16, n_encoder_layers=1, n_heads=2, d_out=16)
    tr = DeepMixTrainer(
        model,
        epochs=40,
        lr=2e-3,
        batch_size=64,
        verbose=False,
        device="cpu",
        amp=False,
        scheduler_kwargs={"lambda_max": 0.05},
    )
    tr.fit(X[:200], Y[:200], C[:200])
    out = permutation_pvalues(model, X[200:], Y[200:], C[200:], n_permutations=20, device="cpu", seed=0)
    assert out["pvalue"].shape == (X.shape[1],)
    assert np.all(out["pvalue"] >= 0) and np.all(out["pvalue"] <= 1)
    assert np.all(out["pvalue_bh"] >= out["pvalue"] - 1e-9)


# --------------------------------------------------------------------------
# Stability selection (smoke)
# --------------------------------------------------------------------------


def test_stability_selection(tiny_data):
    X, Y, C = tiny_data

    def factory():
        return DeepMix(p=X.shape[1], q=C.shape[1], d_embed=8, n_encoder_layers=1, n_heads=2, d_out=16)

    res = stability_selection(
        factory,
        X,
        Y,
        C,
        n_resamples=3,
        subsample_frac=0.5,
        seed=0,
        trainer_kwargs=dict(epochs=30, lr=2e-3, batch_size=32, amp=False, device="cpu", scheduler_kwargs={"lambda_max": 0.1}),
    )
    assert res["selection_prob"].shape == (X.shape[1],)
    assert res["gates_all"].shape == (3, X.shape[1])


# --------------------------------------------------------------------------
# Ensemble-based conformal
# --------------------------------------------------------------------------


def test_conformal_from_ensemble(tiny_data):
    X, Y, C = tiny_data
    n = len(Y)

    def factory():
        return DeepMix(p=X.shape[1], q=C.shape[1], d_embed=8, n_encoder_layers=1, n_heads=2, d_out=16)

    models = fit_ensemble(
        factory,
        X[: n // 2],
        Y[: n // 2],
        C[: n // 2],
        n_members=3,
        seeds=[0, 1, 2],
        trainer_kwargs=dict(epochs=20, lr=2e-3, batch_size=32, amp=False, device="cpu", verbose=False, scheduler_kwargs={"lambda_max": 0.1}),
    )

    # Use middle slice for calibration, last slice for test
    X_cal, y_cal, C_cal = X[n // 2 : 3 * n // 4], Y[n // 2 : 3 * n // 4], C[n // 2 : 3 * n // 4]
    X_te, y_te, C_te = X[3 * n // 4 :], Y[3 * n // 4 :], C[3 * n // 4 :]

    out = split_conformal_from_ensemble(
        models,
        X_cal,
        y_cal,
        X_te,
        C_cal=C_cal,
        C_test=C_te,
        alpha=0.1,
        locally_adaptive=True,
        device="cpu",
    )
    assert out["lo"].shape == out["hi"].shape == y_te.shape
    cov = float(np.mean((y_te >= out["lo"]) & (y_te <= out["hi"])))
    # loose bound because the ensemble is tiny
    assert cov >= 0.6
