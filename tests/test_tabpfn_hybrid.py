"""DeepMix-ICL: TabPFN-hybrid backend end-to-end smoke tests."""
from __future__ import annotations

import numpy as np
import pytest

from deepmix.api import DeepMixSOTA


pytest.importorskip("tabpfn")


@pytest.fixture
def reg_data():
    rng = np.random.default_rng(0)
    n, p, q = 400, 8, 2
    X = rng.normal(size=(n, p)).astype(np.float32)
    C = rng.normal(size=(n, q)).astype(np.float32)
    Y = (0.6 * X[:, 0] - 0.4 * X[:, 3] + 0.3 * X[:, 0] * X[:, 3] + rng.normal(scale=0.5, size=n)).astype(np.float32)
    return X, Y, C


def test_tabpfn_hybrid_fit_predict(reg_data):
    X, Y, C = reg_data
    sota = DeepMixSOTA(
        n_members=2,
        epochs=20,
        device="cpu",
        backend="tabpfn_hybrid",
        tabpfn_n_members=2,
        trainer_kwargs={"lr": 2e-3, "batch_size": 64, "amp": False, "use_swa": False, "mixup_alpha": 0.0},
    )
    sota.fit(X[:300], Y[:300], C[:300])
    y = sota.predict(X[300:], C[300:])
    assert y.shape == (100,)
    assert np.all(np.isfinite(y))


def test_tabpfn_hybrid_intervals(reg_data):
    X, Y, C = reg_data
    sota = DeepMixSOTA(
        n_members=2,
        epochs=20,
        device="cpu",
        backend="tabpfn_hybrid",
        tabpfn_n_members=2,
        trainer_kwargs={"lr": 2e-3, "batch_size": 64, "amp": False, "use_swa": False, "mixup_alpha": 0.0},
    )
    sota.fit(X[:300], Y[:300], C[:300])
    y, lo, hi = sota.predict(X[300:], C[300:], return_interval=True)
    assert lo.shape == hi.shape == (100,)
    assert np.all(hi >= lo)
    # Coverage ideally ~90% on held-out
    cov = float(np.mean((Y[300:] >= lo) & (Y[300:] <= hi)))
    assert cov >= 0.6  # loose lower bound for small smoke


def test_tabpfn_hybrid_interpretability_preserved(reg_data):
    X, Y, C = reg_data
    sota = DeepMixSOTA(
        n_members=2,
        epochs=20,
        device="cpu",
        backend="tabpfn_hybrid",
        tabpfn_n_members=2,
        trainer_kwargs={"lr": 2e-3, "batch_size": 64, "amp": False, "use_swa": False, "mixup_alpha": 0.0},
    )
    sota.fit(X, Y, C)
    w = sota.mixture_weights()
    # Gate-based weights still produced; same contract as pure-DeepMix backend
    assert w["gate_mean"].shape == (X.shape[1],)
    assert w["selection_freq"].shape == (X.shape[1],)
    assert set(np.unique(w["selected"])) <= {0.0, 1.0}


def test_tabpfn_hybrid_permutation_pvalues_use_tabpfn(reg_data):
    X, Y, C = reg_data
    sota = DeepMixSOTA(
        n_members=2,
        epochs=15,
        device="cpu",
        backend="tabpfn_hybrid",
        tabpfn_n_members=2,
        trainer_kwargs={"lr": 2e-3, "batch_size": 64, "amp": False, "use_swa": False, "mixup_alpha": 0.0},
    )
    sota.fit(X, Y, C)
    pv = sota.permutation_pvalues(X, Y, C, n_permutations=5)
    assert pv["predictor"] == "tabpfn"
    assert pv["pvalue"].shape == (X.shape[1],)
    assert np.all(pv["pvalue"] >= 0) and np.all(pv["pvalue"] <= 1)
