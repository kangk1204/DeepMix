"""Smoke tests for newly added env-tox baselines.

Covers: ERS, PLS, PCR, Adaptive Lasso, Sparse Group Lasso, Decision Tree, SVR.
"""
from __future__ import annotations

import numpy as np
import pytest

from deepmix.benchmark.baselines import fit_baseline, predict_baseline


@pytest.fixture
def reg_data():
    rng = np.random.default_rng(0)
    n, p, q = 300, 9, 2
    X = rng.normal(size=(n, p)).astype(np.float32)
    C = rng.normal(size=(n, q)).astype(np.float32)
    beta = np.zeros(p, dtype=np.float32)
    beta[[0, 2, 5]] = [0.8, -0.5, 0.4]
    Y = (X @ beta + 0.1 * C.sum(axis=1) + rng.normal(scale=0.3, size=n)).astype(np.float32)
    return X, Y, C


@pytest.mark.parametrize(
    "name",
    ["ers", "pls", "pcr", "adaptive_lasso", "sparse_group_lasso", "decision_tree", "svr"],
)
def test_baseline_fit_predict(name, reg_data):
    X, Y, C = reg_data
    result = fit_baseline(name, X[:240], Y[:240], C[:240])
    yhat = predict_baseline(result, X[240:], C[240:])
    assert yhat.shape == (60,)
    assert np.all(np.isfinite(yhat))
    assert result.importance.shape == (X.shape[1],)
    assert np.all(result.importance >= 0)
    assert result.selected.shape == (X.shape[1],)
    assert set(np.unique(result.selected)) <= {0.0, 1.0}


@pytest.mark.parametrize(
    "name",
    ["ers", "pls", "pcr", "adaptive_lasso", "sparse_group_lasso"],
)
def test_linear_style_importance_recovers_active(name, reg_data):
    """For linear-style baselines, importance of active features should beat inactive."""
    X, Y, C = reg_data
    result = fit_baseline(name, X, Y, C)
    imp = result.importance
    active = {0, 2, 5}
    # Mean importance of active > mean importance of inactive
    mean_active = np.mean([imp[j] for j in active])
    mean_inactive = np.mean([imp[j] for j in range(len(imp)) if j not in active])
    assert mean_active > mean_inactive, (
        f"{name}: active mean {mean_active:.3f} should exceed inactive mean {mean_inactive:.3f}"
    )
