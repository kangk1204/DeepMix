"""Smoke tests for the expanded baseline registry (20 methods)."""
from __future__ import annotations

import numpy as np
import pytest

from deepmix.benchmark.baselines import BASELINE_REGISTRY, fit_baseline


@pytest.fixture
def tiny_reg():
    rng = np.random.default_rng(0)
    n, p, q = 200, 6, 2
    X = rng.normal(size=(n, p))
    C = rng.normal(size=(n, q))
    y = 0.5 * X[:, 0] - 0.3 * X[:, 2] + rng.normal(scale=0.5, size=n)
    return X, y, C


def test_registry_complete():
    """Core baselines must be registered. Registry may include additional env-tox baselines."""
    expected = {
        "ols", "ridge", "lasso", "elastic_net", "group_lasso",
        "random_forest", "xgboost", "catboost", "lightgbm", "bart",
        "krr_bkmr", "bkmr",
        "wqs", "qgcomp",
        "dml", "super_learner", "gam",
        "mlp", "ft_transformer", "tabpfn",
    }
    assert expected.issubset(set(BASELINE_REGISTRY))
    # Registry may grow with additional env-tox methods (ERS, PLS, PCR, ...)
    assert len(BASELINE_REGISTRY) >= len(expected)


@pytest.mark.parametrize("name", ["catboost", "lightgbm", "bart", "dml", "super_learner", "group_lasso"])
def test_new_baselines_fit_predict(tiny_reg, name):
    X, y, C = tiny_reg
    result = fit_baseline(name, X, y, C)
    assert result.importance.shape == (X.shape[1],)
    yhat = result.predict_fn(X, C)
    assert yhat.shape == (len(y),)
    assert np.all(np.isfinite(yhat))


def test_gam(tiny_reg):
    X, y, C = tiny_reg
    # GAM requires larger sample size for smooth fits
    result = fit_baseline("gam", X, y, C)
    assert result.importance.shape == (X.shape[1],)
    yhat = result.predict_fn(X, C)
    assert yhat.shape == (len(y),)


def test_bkmr(tiny_reg):
    X, y, C = tiny_reg
    result = fit_baseline("bkmr", X, y, C)
    assert result.importance.shape == (X.shape[1],)
    # BKMR should produce length-scale-based importance
    assert result.importance.max() <= 1.0 + 1e-9
