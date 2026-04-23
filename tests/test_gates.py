"""Tests for FeatureGateModule."""

import math
import pytest
import torch

from deepmix.model.gates import FeatureGateModule


def test_gate_shapes():
    p = 10
    gate = FeatureGateModule(p=p)
    X = torch.randn(32, p)

    gate.train()
    X_gated, gates = gate(X)
    assert X_gated.shape == (32, p)
    assert gates.shape == (p,)


def test_gate_range():
    """Gate values must be in [0, 1]."""
    p = 5
    gate = FeatureGateModule(p=p)
    X = torch.randn(20, p)

    gate.train()
    for _ in range(10):
        X_gated, gates = gate(X)
        assert gates.min() >= -1e-6
        assert gates.max() <= 1.0 + 1e-6

    gate.eval()
    _, gates = gate(X)
    assert gates.min() >= -1e-6
    assert gates.max() <= 1.0 + 1e-6


def test_deterministic_eval():
    """In eval mode, gates should be deterministic."""
    p = 8
    gate = FeatureGateModule(p=p)
    X = torch.randn(16, p)

    gate.eval()
    _, g1 = gate(X)
    _, g2 = gate(X)
    assert torch.allclose(g1, g2)


def test_stochastic_train():
    """In train mode, gates should vary (stochastic) across calls."""
    p = 20
    gate = FeatureGateModule(p=p, temperature=0.5)
    X = torch.randn(64, p)

    gate.train()
    samples = [gate(X)[1] for _ in range(10)]
    # Not all samples should be identical
    all_same = all(torch.allclose(samples[0], s) for s in samples[1:])
    assert not all_same


def test_regularization_positive():
    """L0 regularization should be non-negative."""
    p = 10
    gate = FeatureGateModule(p=p)
    reg = gate.regularization()
    assert reg.item() >= 0.0


def test_regularization_differentiable():
    """Regularization should support backprop."""
    p = 6
    gate = FeatureGateModule(p=p)
    reg = gate.regularization()
    reg.backward()
    assert gate.log_alpha.grad is not None


def test_get_selected_features():
    p = 10
    gate = FeatureGateModule(p=p)
    # Force one gate high, rest low
    with torch.no_grad():
        gate.log_alpha.fill_(-5.0)
        gate.log_alpha[3] = 5.0

    mask = gate.get_selected_features(threshold=0.5)
    assert mask[3].item() == 1.0
    assert mask.sum().item() == 1.0


def test_gate_embeddings_shape():
    """gate_embeddings should work on 3D tensor (batch, p, d_embed)."""
    p, d_embed = 10, 16
    gate = FeatureGateModule(p=p)
    H = torch.randn(8, p, d_embed)

    gate.train()
    H_gated, gates = gate.gate_embeddings(H)
    assert H_gated.shape == (8, p, d_embed)
    assert gates.shape == (p,)


def test_gate_embeddings_zeroes_out():
    """When a gate is near zero, corresponding embedding should be near zero."""
    p, d_embed = 5, 8
    gate = FeatureGateModule(p=p)
    with torch.no_grad():
        gate.log_alpha.fill_(-10.0)  # all gates very close to 0
        gate.log_alpha[2] = 10.0     # except gate 2

    gate.eval()
    H = torch.randn(4, p, d_embed)
    H_gated, gates = gate.gate_embeddings(H)

    # Gate 2 should be ~1, others ~0
    assert gates[2].item() > 0.9
    assert H_gated[:, 0, :].abs().max().item() < 0.1


def test_gate_embeddings_invalid_shape():
    gate = FeatureGateModule(p=5)
    with pytest.raises(ValueError):
        gate.gate_embeddings(torch.randn(8, 6, 16))  # wrong p


def test_invalid_p():
    with pytest.raises(ValueError):
        FeatureGateModule(p=0)


def test_invalid_X_shape():
    gate = FeatureGateModule(p=5)
    with pytest.raises(ValueError):
        gate(torch.randn(10, 6))  # wrong p
