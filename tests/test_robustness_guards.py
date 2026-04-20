"""Robustness guards — small-n, classification, and edge cases.

These are regression tests for issues raised in the Linus/Ritchie/Brenner review.
They pin behavior so these specific failure modes cannot return silently.
"""
from __future__ import annotations

import os

os.environ.setdefault("SCIPY_ARRAY_API", "1")

import numpy as np
import pytest
import warnings

warnings.filterwarnings("ignore")

from deepmix.api import DeepMixSOTA
from deepmix.benchmark.baselines import _is_binary_task, fit_baseline


# ── Binary detection edge cases ───────────────────────────────────────────


def test_is_binary_constant_y_is_regression():
    """All-zero or all-one y must NOT be treated as binary (would crash LogReg)."""
    assert not _is_binary_task(np.zeros(50))
    assert not _is_binary_task(np.ones(50))


def test_is_binary_proper_binary():
    assert _is_binary_task(np.array([0, 1, 0, 1], dtype=float))


def test_is_binary_multiclass_returns_false():
    assert not _is_binary_task(np.array([0, 1, 2, 3], dtype=float))
    assert not _is_binary_task(np.array([-1, 1], dtype=float))


# ── Constant-y regression path must not crash ─────────────────────────────


@pytest.mark.parametrize(
    "name",
    ["ers", "pcr", "adaptive_lasso", "sparse_group_lasso", "decision_tree", "svr"],
)
def test_constant_y_does_not_crash_baseline(name):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5)).astype(np.float32)
    y = np.zeros(60, dtype=np.float32)
    r = fit_baseline(name, X, y, None)
    yhat = r.predict_fn(X, None)
    assert yhat.shape == (60,)
    assert np.all(np.isfinite(yhat))


# ── Small-n DeepMixSOTA fit must not crash or produce empty train ─────────


def test_fit_small_n_does_not_crash():
    """n=48 is below the old n_cal=64 floor; fit should succeed, not hang on
    DataLoader(num_samples=0).
    """
    rng = np.random.default_rng(0)
    X = rng.normal(size=(48, 4)).astype(np.float32)
    y = rng.normal(size=48).astype(np.float32)
    sota = DeepMixSOTA(
        n_members=2, epochs=5, device="cpu",
        trainer_kwargs={"amp": False, "batch_size": 8,
                        "use_swa": False, "early_stopping_patience": 3},
    )
    sota.fit(X, y, None)
    yhat = sota.predict(X, None)
    assert yhat.shape == (48,)


def test_fit_very_small_n_raises_clearly():
    """n=12 is too small for split-conformal — must raise a ValueError with
    a clear message, not a cryptic DataLoader crash."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, 4)).astype(np.float32)
    y = rng.normal(size=12).astype(np.float32)
    sota = DeepMixSOTA(
        n_members=2, epochs=5, device="cpu",
        trainer_kwargs={"amp": False, "batch_size": 4,
                        "use_swa": False, "early_stopping_patience": 3},
    )
    with pytest.raises(ValueError, match="split-conformal"):
        sota.fit(X, y, None)


# ── Predict validation on shape mismatches and empty ──────────────────────


def test_predict_empty_returns_zero_row_array():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 4)).astype(np.float32)
    y = rng.normal(size=150).astype(np.float32)
    sota = DeepMixSOTA(
        n_members=2, epochs=3, device="cpu",
        trainer_kwargs={"amp": False, "batch_size": 32,
                        "use_swa": False, "early_stopping_patience": 2},
    )
    sota.fit(X[:100], y[:100], None)
    yhat = sota.predict(np.zeros((0, 4), dtype=np.float32), None)
    assert yhat.shape == (0,)


def test_predict_feature_count_mismatch_raises():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 5)).astype(np.float32)
    y = rng.normal(size=150).astype(np.float32)
    sota = DeepMixSOTA(
        n_members=2, epochs=3, device="cpu",
        trainer_kwargs={"amp": False, "batch_size": 32,
                        "use_swa": False, "early_stopping_patience": 2},
    )
    sota.fit(X[:100], y[:100], None)
    X_bad = np.zeros((10, 3), dtype=np.float32)  # 5 -> 3 mismatch
    with pytest.raises(ValueError, match="Feature count mismatch"):
        sota.predict(X_bad, None)


# ── Classification API surface ────────────────────────────────────────────


def test_classification_predict_returns_probabilities():
    """Classification predict must return values in [0, 1] (not logits)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4)).astype(np.float32)
    logit = 0.8 * X[:, 0] - 0.5 * X[:, 2]
    y = (1.0 / (1.0 + np.exp(-logit)) > 0.5).astype(np.float32)
    sota = DeepMixSOTA(
        task="classification", n_members=2, epochs=5, device="cpu",
        trainer_kwargs={"amp": False, "batch_size": 32,
                        "use_swa": False, "early_stopping_patience": 3},
    )
    sota.fit(X[:160], y[:160], None)
    probs = sota.predict(X[160:], None)
    assert probs.min() >= 0.0 - 1e-6
    assert probs.max() <= 1.0 + 1e-6


def test_classification_report_returns_full_metrics():
    """Classification report() must include AUROC, log_loss, accuracy, brier."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4)).astype(np.float32)
    logit = 0.8 * X[:, 0] - 0.5 * X[:, 2]
    y = (1.0 / (1.0 + np.exp(-logit)) > 0.5).astype(np.float32)
    sota = DeepMixSOTA(
        task="classification", n_members=2, epochs=5, device="cpu",
        trainer_kwargs={"amp": False, "batch_size": 32,
                        "use_swa": False, "early_stopping_patience": 3},
    )
    sota.fit(X[:160], y[:160], None)
    r = sota.report(X[160:], y[160:], None, n_permutations=2)
    assert set(r.keys()) >= {"weights", "validation", "pvalues"}
    v = r["validation"]
    assert set(v.keys()) >= {"auroc", "log_loss", "accuracy", "brier_score", "n"}
    assert 0.0 <= v["log_loss"]
    assert 0.0 <= v["accuracy"] <= 1.0


# ── DML binary path sanity ────────────────────────────────────────────────


def test_dml_binary_outputs_in_probability_range():
    """DML baseline with binary target must emit probabilities, not raw scores."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4)).astype(np.float32)
    logit = 0.8 * X[:, 0] - 0.5 * X[:, 2]
    y = (1.0 / (1.0 + np.exp(-logit)) > 0.5).astype(np.float32)
    r = fit_baseline("dml", X, y, None)
    yhat = r.predict_fn(X, None)
    assert yhat.min() >= 0.0 - 1e-6
    assert yhat.max() <= 1.0 + 1e-6


def test_dml_prediction_uses_covariates_in_regression_mode():
    """DML benchmark predictions must remain covariate-aware.

    The old implementation discarded C entirely at predict time.
    """
    rng = np.random.default_rng(0)
    n = 240
    X = np.zeros((n, 4), dtype=np.float32)
    C = rng.normal(size=(n, 2)).astype(np.float32)
    y = (2.0 * C[:, 0] - 1.5 * C[:, 1] + rng.normal(scale=0.1, size=n)).astype(np.float32)
    r = fit_baseline("dml", X, y, C)
    x_probe = np.zeros((16, 4), dtype=np.float32)
    c_low = np.zeros((16, 2), dtype=np.float32)
    c_high = np.ones((16, 2), dtype=np.float32)
    pred_low = r.predict_fn(x_probe, c_low)
    pred_high = r.predict_fn(x_probe, c_high)
    assert pred_low.shape == pred_high.shape == (16,)
    assert np.all(np.isfinite(pred_low))
    assert np.all(np.isfinite(pred_high))
    assert not np.allclose(pred_low, pred_high)
