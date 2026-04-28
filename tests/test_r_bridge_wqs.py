import numpy as np

from deepmix.benchmark import r_bridge
from deepmix.benchmark.baselines import BaselineResult


def test_gwqs_direction_error_detector_matches_observed_message():
    err = RuntimeError(
        'Error in mean_weight_f(bres, b1_pos = b1_pos, par = "stat") : '
        "There are no b1 or bint values in the specified direction(s) among "
        "the bootstrapped models"
    )

    assert r_bridge._is_gwqs_direction_error(err)
    assert not r_bridge._is_gwqs_direction_error(RuntimeError("unrelated R error"))


def test_wqs_r_python_fallback_preserves_benchmark_contract(monkeypatch):
    def fake_fit_wqs(X, y, C, n_quantiles, n_bootstrap):
        importance = np.array([0.8, 0.2])
        selected = np.array([1.0, 0.0])

        def predict_fn(Xt, Ct):
            return np.full(Xt.shape[0], float(np.mean(y)))

        return BaselineResult(
            name="wqs",
            model={"weights": importance},
            importance=importance,
            selected=selected,
            predict_fn=predict_fn,
        )

    monkeypatch.setattr(r_bridge, "_fit_wqs", fake_fit_wqs)
    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.25]])
    y = np.array([1.0, 2.0, 3.0])

    result = r_bridge._fallback_wqs_r(
        X,
        y,
        None,
        q=4,
        b=100,
        reason="direction failure",
    )

    assert result.name == "wqs_r"
    assert result.metadata["wqs_r"]["fallback"] == "python_wqs"
    assert result.metadata["wqs_r"]["requested_bootstraps"] == 100
    assert result.metadata["wqs_r"]["fallback_bootstraps"] == 50
    np.testing.assert_allclose(result.importance, [0.8, 0.2])
    np.testing.assert_allclose(result.predict_fn(X, None), [2.0, 2.0, 2.0])


def test_generic_r_bridge_fallback_preserves_name_and_provenance():
    importance = np.array([0.7, 0.3])
    selected = np.array([1.0, 0.0])

    def predict_fn(Xt, Ct):
        return np.zeros(Xt.shape[0])

    fallback = BaselineResult(
        name="bkmr",
        model={"kind": "python"},
        importance=importance,
        selected=selected,
        predict_fn=predict_fn,
    )

    result = r_bridge._fallback_r_baseline(
        "bkmr_r",
        "bkmr",
        fallback,
        reason="R linear algebra failure",
    )

    assert result.name == "bkmr_r"
    assert result.metadata["bkmr_r"]["fallback"] == "bkmr"
    assert result.metadata["bkmr_r"]["reason"] == "R linear algebra failure"
    assert result.model["r_bridge_fallback"] == "bkmr"
    np.testing.assert_allclose(result.importance, importance)
    np.testing.assert_allclose(result.predict_fn(np.ones((3, 2)), None), np.zeros(3))
