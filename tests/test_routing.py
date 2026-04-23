"""Tests for ``deepmix.routing.route_backend`` and ``backend='auto'`` in DeepMixSOTA (T3.3)."""
from __future__ import annotations

import os

os.environ.setdefault("SCIPY_ARRAY_API", "1")

import numpy as np
import pytest

from deepmix.routing import RoutingDecision, route_backend


class TestRouteBackend:
    def test_small_n_picks_deepmix(self) -> None:
        decision = route_backend(n=100, p=8)
        assert decision.backend == "deepmix"
        assert "small-n" in decision.reason

    def test_small_ratio_picks_deepmix(self) -> None:
        # n=300 is above n_small=200 but n/p=15 < ratio_small=20
        decision = route_backend(n=300, p=20)
        assert decision.backend == "deepmix"

    def test_large_n_picks_tabpfn(self) -> None:
        decision = route_backend(n=1000, p=10)
        assert decision.backend == "tabpfn_hybrid"
        assert "large-n" in decision.reason

    def test_edge_of_thresholds(self) -> None:
        # Just below n_small → deepmix
        d1 = route_backend(n=199, p=5)
        assert d1.backend == "deepmix"
        # Just at n_small with healthy ratio → tabpfn_hybrid
        d2 = route_backend(n=200, p=5)
        assert d2.backend == "tabpfn_hybrid"

    def test_invalid_input(self) -> None:
        with pytest.raises(ValueError):
            route_backend(n=0, p=5)
        with pytest.raises(ValueError):
            route_backend(n=100, p=0)

    def test_decision_is_frozen(self) -> None:
        decision = route_backend(n=1000, p=10)
        assert isinstance(decision, RoutingDecision)
        with pytest.raises(Exception):
            decision.backend = "other"  # type: ignore[misc]


class TestBackendAutoIntegration:
    """Smoke test that DeepMixSOTA resolves backend='auto' correctly."""

    def test_auto_routes_small_n_to_deepmix(self) -> None:
        from deepmix.api import DeepMixSOTA

        rng = np.random.default_rng(0)
        X = rng.normal(size=(120, 6)).astype(np.float32)
        y = (X[:, 0] * 0.5 + rng.normal(scale=0.3, size=120)).astype(np.float32)
        sota = DeepMixSOTA(
            backend="auto", n_members=1, epochs=3, device="cpu",
            trainer_kwargs={"amp": False, "batch_size": 32, "use_swa": False,
                            "early_stopping_patience": 3},
        )
        sota.fit(X, y)
        assert sota.backend == "deepmix"
        assert sota._route_decision is not None
        assert sota._route_decision.backend == "deepmix"

    def test_auto_sets_route_decision_to_none_when_not_auto(self) -> None:
        from deepmix.api import DeepMixSOTA

        rng = np.random.default_rng(0)
        X = rng.normal(size=(120, 4)).astype(np.float32)
        y = (X[:, 0] + rng.normal(scale=0.3, size=120)).astype(np.float32)
        sota = DeepMixSOTA(
            backend="deepmix", n_members=1, epochs=3, device="cpu",
            trainer_kwargs={"amp": False, "batch_size": 32, "use_swa": False,
                            "early_stopping_patience": 3},
        )
        sota.fit(X, y)
        assert sota._route_decision is None
