"""Regression tests for the 2026-04-25 ultra-precise code review.

Each test pins one of the bugs that the review identified so that future
refactors cannot silently regress the fix.

Mapping of test → bug:
    B1 → ``test_selection_metrics_respects_pred_selected``
    B2 → ``test_tabpfn_hybrid_conformal_uses_consistent_sigma``
    B7 → ``test_dose_response_tabpfn_response_spread_key``
    B8 → ``test_nhanes_like_train_test_standardization_is_train_only``
    C1 → ``test_permutation_pvalues_uses_fresh_per_feature_permutation``
"""
from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from deepmix.benchmark.metrics import selection_metrics


# ---------------------------------------------------------------------------
# B1: selection_metrics
# ---------------------------------------------------------------------------


def test_selection_metrics_respects_pred_selected():
    """When both `pred_selected` and `importance` are given, the explicit mask
    must define the selection set; `importance` is only used for AUROC.

    Pre-fix behavior selected via |importance|/max(|importance|) >= 0.5,
    yielding 3 selected features even when the mask said 0.
    """
    gates = np.array([0.21, 0.30, 0.45, 0.20, 0.42])  # all below 0.5
    mask = (gates >= 0.5).astype(float)               # all zeros
    out = selection_metrics(
        true_active=[0, 2],
        pred_selected=mask,
        importance=gates,
        p=5,
    )
    assert out["n_selected"] == 0.0
    # No predictions → recall = 0 (no true positives recovered).
    assert out["recall"] == 0.0
    # AUROC of the importance ranking should still be defined.
    assert np.isfinite(out["auroc_selection"])


def test_selection_metrics_falls_back_to_importance_when_no_mask():
    """Without `pred_selected`, the importance-thresholding rule still applies."""
    imp = np.array([0.9, 0.1, 0.5, 0.05, 0.8])
    out = selection_metrics(true_active=[0, 4], importance=imp, p=5)
    assert out["n_selected"] >= 2


# ---------------------------------------------------------------------------
# B2: TabPFN-hybrid conformal sigma symmetry
# ---------------------------------------------------------------------------


def test_tabpfn_hybrid_conformal_uses_consistent_sigma():
    """Calibration-time and predict-time sigma must be built by the same
    helper. If the cached _cal_dm_mean is None (DM-std unavailable at cal
    time), predict() must NOT silently blend in test-side DM-std."""
    from deepmix.api import DeepMixSOTA

    sota = DeepMixSOTA(n_members=1, epochs=1, device="cpu", task="regression")
    # Forge a minimal-state fitted instance — no real fit needed for this test.
    sota._fitted = True
    sota._fit_p = 4
    sota._fit_q = 0
    sota.backend = "tabpfn_hybrid"
    sota._tabpfn_members = [object()]  # truthy
    sota._cal_tabpfn_std = 0.5
    sota._cal_dm_mean = None  # DM-std was not usable on the cal split

    # Both arms of _build_local_sigma should now ignore dm_std.
    tabpfn_std = np.array([0.4, 0.6, 0.5, 0.45], dtype=np.float64)
    dm_std = np.array([0.1, 0.2, 0.15, 0.18], dtype=np.float64)
    fallback = sota._build_local_sigma(tabpfn_std, dm_std)
    np.testing.assert_allclose(fallback, tabpfn_std)

    # When BOTH cached scales are valid, blending should match the cal-time
    # formula exactly so q_hat-based intervals stay calibrated.
    sota._cal_dm_mean = 0.15
    expected = 0.5 * (
        tabpfn_std / (sota._cal_tabpfn_std + 1e-9)
        + dm_std / (sota._cal_dm_mean + 1e-9)
    ) * (sota._cal_tabpfn_std + 1e-9)
    blended = sota._build_local_sigma(tabpfn_std, dm_std)
    np.testing.assert_allclose(blended, expected)


# ---------------------------------------------------------------------------
# B7: dose_response_tabpfn key naming
# ---------------------------------------------------------------------------


def test_dose_response_tabpfn_response_spread_key():
    """``response_spread_across_rows`` is the new explicit key; the legacy
    ``response_std`` alias must remain in the dict for backwards-compatible
    callers (e.g. previously-saved benchmark dumps)."""
    from deepmix.api import DeepMixSOTA

    sota = DeepMixSOTA(n_members=1, epochs=1, device="cpu", task="regression")
    sota._fitted = True
    sota.backend = "tabpfn_hybrid"

    class _StubTabPFN:
        def predict(self, XC):
            return np.full(XC.shape[0], 1.5, dtype=float)

    sota._tabpfn_members = [_StubTabPFN()]
    X = np.random.default_rng(0).normal(size=(20, 3)).astype(np.float32)

    out = sota.dose_response_tabpfn(X, feature_idx=0, n_points=5, n_bootstrap=8)
    assert "response_spread_across_rows" in out
    assert "response_std" in out  # legacy alias preserved
    np.testing.assert_allclose(
        out["response_spread_across_rows"], out["response_std"]
    )


# ---------------------------------------------------------------------------
# B8: nhanes_like train/test split standardization
# ---------------------------------------------------------------------------


def test_nhanes_like_train_test_standardization_is_train_only():
    """After the fix, training-side X must be standardized using train-set
    mu/sd only — i.e. the train block has empirical mean ≈ 0 and std ≈ 1
    while the test block does NOT necessarily satisfy that."""
    from deepmix.benchmark.nhanes_like import NhanesLikeConfig, simulate_nhanes_like

    data = simulate_nhanes_like(NhanesLikeConfig(seed=0, n=600, p=10, q=4, n_active=3))
    X_tr = np.asarray(data["train"]["X"])
    X_te = np.asarray(data["test"]["X"])
    # Training block: standardized with its own moments.
    np.testing.assert_allclose(X_tr.mean(axis=0), 0.0, atol=5e-6)
    np.testing.assert_allclose(X_tr.std(axis=0), 1.0, atol=5e-2)
    # Test block: NOT necessarily centered at 0 / unit variance — that would
    # mean the moments were re-fit on test, which is exactly the leakage we
    # were avoiding.
    assert not np.allclose(X_te.mean(axis=0), 0.0, atol=1e-6) \
        or not np.allclose(X_te.std(axis=0), 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# C1: permutation p-values use fresh per-feature permutations
# ---------------------------------------------------------------------------


def test_permutation_pvalues_uses_fresh_per_feature_permutation():
    """For a single-feature model on independent data, every (rep, j) call
    should consume a fresh permutation; we verify by counting the number
    of ``rng.permutation`` calls."""
    import deepmix.analysis.pvalues as pv_mod
    from deepmix.model.deepmix import DeepMix

    n, p, n_perm = 30, 4, 5
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = rng.normal(size=n).astype(np.float32)

    model = DeepMix(p=p, q=0, d_embed=8, subnet_hidden=8, n_encoder_layers=1, d_out=8)

    perm_calls = {"count": 0}
    real_default_rng = np.random.default_rng

    class _CountingGen:
        def __init__(self, base):
            self._base = base

        def permutation(self, n):
            perm_calls["count"] += 1
            return self._base.permutation(n)

        def __getattr__(self, item):
            return getattr(self._base, item)

    def _wrapped_rng(seed=0):
        return _CountingGen(real_default_rng(seed))

    with patch("deepmix.analysis.pvalues.np.random.default_rng", side_effect=_wrapped_rng):
        pv_mod.permutation_pvalues(
            model, X, y, C=None, n_permutations=n_perm, task="regression",
            device="cpu", seed=0, fdr_alpha=0.1,
        )

    # Every (rep, j) iteration should have drawn its own permutation.
    assert perm_calls["count"] == n_perm * p


if __name__ == "__main__":
    pytest.main([__file__, "-x", "-q"])
