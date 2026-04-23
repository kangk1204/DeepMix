"""Tests for benchmark module: baselines, metrics, NHANES-like simulator."""
from __future__ import annotations

import numpy as np
import pytest

from deepmix.benchmark.baselines import fit_baseline, BASELINE_REGISTRY
from deepmix.benchmark.metrics import (
    regression_metrics,
    selection_metrics,
    classification_metrics,
    coverage_width,
)
from deepmix.benchmark.nhanes_like import NhanesLikeConfig, simulate_nhanes_like


def test_nhanes_like_structure():
    d = simulate_nhanes_like(NhanesLikeConfig(n=200, p=8, q=2, n_active=3, seed=0))
    assert d["train"]["X"].shape[1] == 8
    assert d["train"]["C"].shape[1] == 2
    assert "active_idx" in d["truth"]
    assert len(d["truth"]["active_idx"]) == 3
    # Test/train split sums to n
    assert len(d["train"]["y"]) + len(d["test"]["y"]) == 200
    # X columns standardized
    assert np.allclose(d["train"]["X"].mean(axis=0), 0, atol=0.2)
    # True psi finite
    assert np.isfinite(d["truth"]["true_psi_delta1"])


def test_regression_metrics_basic():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    yh = y.copy()
    m = regression_metrics(y, yh)
    assert m["rmse"] == 0
    assert m["r2"] == 1.0


def test_selection_metrics_basic():
    true = {0, 2, 4}
    imp = np.array([0.8, 0.1, 0.7, 0.05, 0.9, 0.02, 0.01])
    m = selection_metrics(true, importance=imp, p=7, threshold=0.5)
    assert 0.0 <= m["recall"] <= 1.0
    assert 0.0 <= m["specificity"] <= 1.0
    # Ranking-based AUROC should be strong for this separable case
    assert m["auroc_selection"] >= 0.9


def test_classification_metrics():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    m = classification_metrics(y, p)
    assert m["auc"] == 1.0
    assert m["accuracy"] == 1.0


def test_coverage_width():
    y = np.array([0.0, 1.0, 2.0])
    lo = y - 1.0
    hi = y + 1.0
    cv = coverage_width(y, lo, hi)
    assert cv["coverage"] == 1.0
    assert cv["mean_width"] == 2.0


@pytest.mark.parametrize(
    "name",
    ["ols", "lasso", "elastic_net", "random_forest", "xgboost", "krr_bkmr", "qgcomp"],
)
def test_baselines_run_on_tiny_data(name):
    rng = np.random.default_rng(0)
    n, p, q = 150, 6, 2
    X = rng.normal(size=(n, p))
    C = rng.normal(size=(n, q))
    y = 0.5 * X[:, 0] - 0.4 * X[:, 2] + rng.normal(scale=0.5, size=n)
    res = fit_baseline(name, X, y, C)
    assert res.importance.shape == (p,)
    assert res.selected.shape == (p,)
    y_pred = res.predict_fn(X, C)
    assert y_pred.shape == (n,)


def test_registry_keys_complete():
    for k in ["ols", "lasso", "elastic_net", "random_forest", "xgboost", "krr_bkmr", "wqs", "qgcomp", "mlp", "ft_transformer"]:
        assert k in BASELINE_REGISTRY
