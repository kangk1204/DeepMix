"""SharedExposureSubnet → ExposureSubnetBank materialization equivalence."""
from __future__ import annotations

import torch

from deepmix.model.exposure_subnet import (
    ExposureSubnetBank,
    SharedExposureSubnet,
)


def test_shared_forward_shapes():
    shared = SharedExposureSubnet(d_embed=12, hidden_dim=24, n_layers=2, feature_id_dim=6, p_max=20)
    X = torch.randn(8, 10)
    H = shared(X)
    assert H.shape == (8, 10, 12)


def test_materialize_equivalence():
    """SharedExposureSubnet(X) == materialize_per_feature()(X) to high precision."""
    torch.manual_seed(0)
    shared = SharedExposureSubnet(
        d_embed=16, hidden_dim=32, n_layers=2, feature_id_dim=8, p_max=32, dropout=0.0
    )
    shared.eval()

    p = 12
    X = torch.randn(4, p)
    expected = shared(X)

    bank = shared.materialize_per_feature(p=p)
    bank.eval()
    actual = bank(X)

    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5), (
        f"max abs diff = {(actual - expected).abs().max().item()}"
    )


def test_materialize_with_custom_feature_ids():
    """Using non-default feature_ids should still produce equivalent output."""
    torch.manual_seed(1)
    shared = SharedExposureSubnet(d_embed=8, hidden_dim=16, n_layers=2, feature_id_dim=4, p_max=20)
    shared.eval()

    p = 5
    custom_ids = torch.tensor([7, 3, 15, 0, 11])
    X = torch.randn(3, p)
    expected = shared(X, feature_ids=custom_ids)

    bank = shared.materialize_per_feature(p=p, feature_ids=custom_ids)
    bank.eval()
    actual = bank(X)

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_materialize_p_less_than_p_max():
    shared = SharedExposureSubnet(d_embed=8, hidden_dim=16, n_layers=2, feature_id_dim=4, p_max=64)
    bank = shared.materialize_per_feature(p=3)
    assert bank.p == 3
    X = torch.randn(2, 3)
    H = bank(X)
    assert H.shape == (2, 3, 8)


def test_materialize_rejects_p_exceeding_p_max():
    shared = SharedExposureSubnet(d_embed=4, hidden_dim=8, n_layers=1, feature_id_dim=2, p_max=10)
    try:
        shared.materialize_per_feature(p=20)
    except ValueError as e:
        assert "p_max" in str(e)
    else:
        raise AssertionError("Expected ValueError for p > p_max")


def test_shared_supports_different_p_in_same_instance():
    """A single shared module can handle p=5 then p=20 without re-init."""
    shared = SharedExposureSubnet(d_embed=8, hidden_dim=16, n_layers=2, feature_id_dim=4, p_max=30)
    H5 = shared(torch.randn(2, 5))
    H20 = shared(torch.randn(2, 20))
    assert H5.shape == (2, 5, 8)
    assert H20.shape == (2, 20, 8)
