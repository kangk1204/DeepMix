"""Tests for FTEncoder module."""
from __future__ import annotations

import pytest
import torch

from deepmix import DeepMix, FTEncoder, FTEncoderBlock


def test_ft_encoder_block_shapes():
    block = FTEncoderBlock(d_model=16, n_heads=4, dropout=0.0)
    x = torch.randn(4, 7, 16)
    out = block(x)
    assert out.shape == x.shape


def test_ft_encoder_block_gate_bias_masks_attention():
    """Setting gate_bias to -inf for one position effectively zeroes its contribution."""
    torch.manual_seed(0)
    block = FTEncoderBlock(d_model=16, n_heads=4, dropout=0.0)
    block.eval()
    x = torch.randn(2, 5, 16)
    bias_none = torch.zeros(5)
    bias_mask = torch.zeros(5)
    bias_mask[2] = -1e9
    out_full = block(x, gate_bias=bias_none)
    out_masked = block(x, gate_bias=bias_mask)
    # The two outputs must differ at least somewhere (attention distribution changed)
    assert not torch.allclose(out_full, out_masked)


def test_ft_encoder_forward_shapes():
    enc = FTEncoder(p=8, q=3, d_embed=16, n_heads=4, n_layers=2, d_out=24, dropout=0.0)
    H = torch.randn(3, 8, 16)
    C = torch.randn(3, 3)
    gates = torch.rand(8)
    z, H_out = enc(H, C, gates)
    assert z.shape == (3, 24)
    assert H_out.shape == (3, 8, 16)


def test_ft_encoder_without_covariates():
    enc = FTEncoder(p=5, q=0, d_embed=8, n_heads=2, n_layers=1, d_out=16, dropout=0.0)
    H = torch.randn(2, 5, 8)
    z, H_out = enc(H, None)
    assert z.shape == (2, 16)
    assert H_out.shape == (2, 5, 8)


def test_deepmix_ft_encoder_end_to_end():
    model = DeepMix(p=10, q=2, d_embed=16, n_heads=4, n_encoder_layers=2, d_out=32, encoder="ft")
    X = torch.randn(4, 10)
    C = torch.randn(4, 2)
    y, x_hat, gates = model(X, C)
    assert y.shape == (4, 1)
    assert x_hat.shape == (4, 10)
    assert gates.shape == (10,)

    # Use composite loss so both heads receive gradient
    (y.sum() + x_hat.sum()).backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, name


def test_deepmix_attention_encoder_still_works():
    model = DeepMix(p=6, q=2, d_embed=8, n_heads=2, d_out=16, encoder="attn")
    X = torch.randn(3, 6)
    C = torch.randn(3, 2)
    y, x_hat, gates = model(X, C)
    assert y.shape == (3, 1)
    assert x_hat.shape == (3, 6)
