from __future__ import annotations

from types import MethodType

import numpy as np

from deepmix.analysis.mixture_explanation import write_mixture_explanation_markdown
from deepmix.api import DeepMixSOTA


def test_explain_mixture_returns_researcher_facing_schema(tmp_path) -> None:
    model = DeepMixSOTA()
    model._fitted = True
    model.backend = "deepmix"
    model.task = "regression"
    model.conformal_alpha = 0.1
    model._tabpfn_members = []

    weights = {
        "gate_mean": np.array([0.90, 0.82, 0.10]),
        "selection_freq": np.array([0.95, 0.80, 0.05]),
        "importance": np.array([0.85, 0.72, 0.02]),
        "selected": np.array([True, True, False]),
        "ci_lower": np.array([0.70, 0.60, 0.00]),
        "ci_upper": np.array([0.99, 0.92, 0.20]),
    }

    def fake_predict(self, X, C=None, return_interval=False):
        mean = X[:, 0] + 0.5 * X[:, 1] + 0.2 * X[:, 0] * X[:, 1]
        if return_interval:
            return mean, mean - 1.0, mean + 1.0
        return mean

    def fake_pvalues(self, X, Y, C=None, n_permutations=200, fdr_alpha=0.05):
        return {
            "pvalue_bh": np.array([0.01, 0.03, 0.80]),
            "rejected": np.array([True, True, False]),
            "fdr_alpha": fdr_alpha,
            "n_permutations": n_permutations,
        }

    def fake_psi(self, X, C=None, delta_quantile=0.1, n_bootstrap=200, seed=0, estimator="tabpfn"):
        if estimator == "qgcomp":
            return {
                "psi_hat": 0.15,
                "ci_low": 0.05,
                "ci_high": 0.25,
                "estimator": estimator,
                "predictor": estimator,
                "n_bootstrap": n_bootstrap,
            }
        return {
            "psi_hat": 0.12,
            "ci_low": -0.02,
            "ci_high": 0.20,
            "estimator": estimator,
            "predictor": "deepmix_ensemble",
            "warning": "boundary bias sensitivity",
            "n_bootstrap": n_bootstrap,
        }

    model.mixture_weights = lambda: weights
    model.predict = MethodType(fake_predict, model)
    model.permutation_pvalues = MethodType(fake_pvalues, model)
    model.mixture_effect_psi = MethodType(fake_psi, model)

    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3)).astype(np.float32)
    y = X[:, 0] + 0.5 * X[:, 1]

    explanation = model.explain_mixture(
        X,
        y,
        names=["Lead", "Cadmium", "Mercury"],
        top_k=2,
        top_pairs=1,
        n_permutations=7,
        dose_response_top_k=1,
        dose_response_bootstrap=4,
    )

    assert explanation["schema_version"] == "deepmix.mixture_explanation.v1"
    assert explanation["components"][0]["exposure"] == "Lead"
    assert explanation["components"][0]["direction"]["label"] in {"positive", "negative", "flat"}
    assert explanation["pairs"][0]["exposures"] == ["Lead", "Cadmium"]
    assert explanation["mixture_effects"]["qgcomp"]["psi_hat"] == 0.15
    assert "conservative_union" in explanation["mixture_effects"]
    assert explanation["calibration"]["coverage_target"] == 0.9
    assert explanation["provenance"]["n_permutations"] == 7
    assert "causal effects" in " ".join(explanation["limitations"])

    out = tmp_path / "explanation.md"
    write_mixture_explanation_markdown(explanation, out)
    text = out.read_text()
    assert "DeepMix Mixture Explanation" in text
    assert "Lead + Cadmium" in text


def test_conservative_union_psi_uses_widest_available_component_interval() -> None:
    class _StubSOTA(DeepMixSOTA):
        def mixture_effect_psi(self, X, C=None, delta_quantile=0.1, n_bootstrap=200, seed=0, estimator="tabpfn"):
            if estimator == "conservative_union":
                return DeepMixSOTA.mixture_effect_psi(
                    self,
                    X,
                    C,
                    delta_quantile=delta_quantile,
                    n_bootstrap=n_bootstrap,
                    seed=seed,
                    estimator=estimator,
                )
            mapping = {
                "tabpfn": {"psi_hat": 0.10, "ci_low": 0.00, "ci_high": 0.20},
                "qgcomp": {"psi_hat": 0.20, "ci_low": 0.10, "ci_high": 0.30},
                "bkmr_proxy": {"psi_hat": 0.30, "ci_low": -0.10, "ci_high": 0.50},
            }
            out = dict(mapping[estimator])
            out.update({"estimator": estimator, "n_bootstrap": n_bootstrap})
            return out

    model = _StubSOTA()
    model._fitted = True

    out = model.mixture_effect_psi(
        np.zeros((12, 3), dtype=np.float32),
        estimator="conservative_union",
    )

    assert out["psi_hat"] == 0.20
    assert out["ci_low"] == -0.10
    assert out["ci_high"] == 0.50
    assert set(out["component_estimators"]) == {"tabpfn", "qgcomp", "bkmr_proxy"}
