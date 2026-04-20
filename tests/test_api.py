"""Tests for DeepMixSOTA high-level API."""
from __future__ import annotations

import numpy as np
import pytest

from deepmix.analysis.selection_utils import (
    DEFAULT_ENSEMBLE_MEAN_THRESHOLD,
    select_from_ensemble,
)
from deepmix.api import DeepMixSOTA
from deepmix.training.trainer import ensemble_gates


@pytest.fixture
def reg_data():
    rng = np.random.default_rng(0)
    n, p, q = 500, 8, 2
    X = rng.normal(size=(n, p)).astype(np.float32)
    C = rng.normal(size=(n, q)).astype(np.float32)
    Y = (0.6 * X[:, 0] - 0.4 * X[:, 2] + 0.3 * X[:, 5] + 0.25 * X[:, 0] * X[:, 2] + rng.normal(scale=0.5, size=n)).astype(np.float32)
    return X, Y, C


def test_api_fit_predict_interval(reg_data):
    X, Y, C = reg_data
    sota = DeepMixSOTA(
        n_members=3,
        epochs=60,
        device="cpu",
        trainer_kwargs={"lr": 2e-3, "batch_size": 64, "amp": False, "use_swa": False, "mixup_alpha": 0.0},
    )
    sota.fit(X[:400], Y[:400], C[:400])
    y_pred = sota.predict(X[400:], C[400:])
    assert y_pred.shape == (100,)
    y_pred, lo, hi = sota.predict(X[400:], C[400:], return_interval=True)
    assert lo.shape == hi.shape == (100,)
    assert np.all(hi >= lo)


def test_api_mixture_weights(reg_data):
    X, Y, C = reg_data
    sota = DeepMixSOTA(
        n_members=3,
        epochs=40,
        device="cpu",
        trainer_kwargs={"lr": 2e-3, "batch_size": 64, "amp": False, "use_swa": False, "mixup_alpha": 0.0},
    )
    sota.fit(X, Y, C)
    w = sota.mixture_weights()
    assert w["gate_mean"].shape == (X.shape[1],)
    assert w["selection_freq"].shape == (X.shape[1],)
    assert set(np.unique(w["selected"])) <= {0.0, 1.0}
    assert abs(w["normalized_weights"].sum() - 1.0) < 1e-5
    expected_selected = select_from_ensemble(
        ensemble_gates(sota.members),
        mean_threshold=DEFAULT_ENSEMBLE_MEAN_THRESHOLD,
        freq_threshold=sota.stability_threshold,
        strategy="mean_and_freq",
    )
    np.testing.assert_array_equal(w["selected"], expected_selected)


def test_api_report(reg_data):
    X, Y, C = reg_data
    sota = DeepMixSOTA(
        n_members=2,
        epochs=30,
        device="cpu",
        trainer_kwargs={"lr": 2e-3, "batch_size": 64, "amp": False, "use_swa": False, "mixup_alpha": 0.0},
    )
    sota.fit(X[:400], Y[:400], C[:400])
    rep = sota.report(X[400:], Y[400:], C[400:], n_permutations=5)
    assert "weights" in rep
    assert "validation" in rep
    assert "rmse" in rep["validation"]
    assert "coverage" in rep["validation"]
