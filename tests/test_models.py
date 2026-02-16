"""Unit tests for DeepMix model modules."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from deepmix.models.exposure_subnet import ExposureSubnet
from deepmix.models.interaction_module import InteractionModule
from deepmix.models.imn_regressor import (
    DeepMixRegressor,
    TrainConfig,
    train_deepmix,
    train_deepmix_early_stopping,
    grad_weights,
    _resolve_device,
)
from deepmix.models.mixture_transformer import EMTRegressor


# ---------------------------------------------------------------------------
# ExposureSubnet
# ---------------------------------------------------------------------------
class TestExposureSubnet:
    def test_output_shape(self):
        net = ExposureSubnet(hidden_dim=16)
        x = torch.randn(8, 1)
        out = net(x)
        assert out.shape == (8, 1)

    def test_gradient_flows(self):
        net = ExposureSubnet(hidden_dim=16)
        x = torch.randn(4, 1, requires_grad=True)
        out = net(x)
        out.sum().backward()
        assert x.grad is not None
        assert x.grad.shape == (4, 1)

    def test_dropout_valid_range(self):
        ExposureSubnet(hidden_dim=16, dropout=0.5)
        with pytest.raises(ValueError):
            ExposureSubnet(hidden_dim=16, dropout=1.0)
        with pytest.raises(ValueError):
            ExposureSubnet(hidden_dim=16, dropout=-0.1)


# ---------------------------------------------------------------------------
# InteractionModule
# ---------------------------------------------------------------------------
class TestInteractionModule:
    def test_output_shape(self):
        mod = InteractionModule(p=5, embed_dim=8)
        X = torch.randn(16, 5)
        out = mod(X)
        assert out.shape == (16,)

    def test_attention_symmetry(self):
        mod = InteractionModule(p=4, embed_dim=8)
        X = torch.randn(32, 4)
        attn = mod.attention_mean(X)
        assert attn.shape == (4, 4)
        assert torch.allclose(attn, attn.T, atol=1e-6)

    def test_p_must_be_ge_2(self):
        with pytest.raises(ValueError):
            InteractionModule(p=1)

    def test_gradient_flows(self):
        mod = InteractionModule(p=3, embed_dim=8)
        X = torch.randn(8, 3, requires_grad=True)
        out = mod(X)
        out.sum().backward()
        assert X.grad is not None

    def test_wrong_input_shape_raises(self):
        mod = InteractionModule(p=3)
        with pytest.raises(ValueError):
            mod(torch.randn(8, 5))


# ---------------------------------------------------------------------------
# DeepMixRegressor (IMN)
# ---------------------------------------------------------------------------
class TestDeepMixRegressor:
    def test_forward_no_confounders(self):
        model = DeepMixRegressor(p=4, k=0, hidden_dim=16)
        X = torch.randn(8, 4)
        y = model(X)
        assert y.shape == (8,)

    def test_forward_with_confounders(self):
        model = DeepMixRegressor(p=3, k=2, hidden_dim=16)
        X = torch.randn(8, 3)
        C = torch.randn(8, 2)
        y = model(X, C)
        assert y.shape == (8,)

    def test_forward_with_interactions(self):
        model = DeepMixRegressor(p=4, k=0, hidden_dim=16, interactions=True)
        X = torch.randn(8, 4)
        y = model(X)
        assert y.shape == (8,)
        assert model.interaction_module is not None

    def test_missing_confounders_raises(self):
        model = DeepMixRegressor(p=3, k=2, hidden_dim=16)
        X = torch.randn(8, 3)
        with pytest.raises(ValueError, match="confounders"):
            model(X)

    def test_wrong_X_shape_raises(self):
        model = DeepMixRegressor(p=3, k=0, hidden_dim=16)
        with pytest.raises(ValueError):
            model(torch.randn(8, 5))

    def test_predict_numpy(self):
        model = DeepMixRegressor(p=3, k=0, hidden_dim=16)
        X = np.random.randn(8, 3).astype(np.float32)
        y = model.predict(X, None, device="cpu")
        assert isinstance(y, np.ndarray)
        assert y.shape == (8,)

    def test_gradient_flows(self):
        model = DeepMixRegressor(p=3, k=0, hidden_dim=16)
        X = torch.randn(4, 3, requires_grad=True)
        y = model(X)
        y.sum().backward()
        assert X.grad is not None

    def test_p_must_be_positive(self):
        with pytest.raises(ValueError):
            DeepMixRegressor(p=0, k=0)

    def test_k_must_be_nonneg(self):
        with pytest.raises(ValueError):
            DeepMixRegressor(p=3, k=-1)


# ---------------------------------------------------------------------------
# EMTRegressor (Transformer)
# ---------------------------------------------------------------------------
class TestEMTRegressor:
    def test_forward_no_confounders(self):
        model = EMTRegressor(p=4, k=0, d_model=16, n_heads=2, n_layers=1)
        X = torch.randn(8, 4)
        y = model(X)
        assert y.shape == (8,)

    def test_forward_with_confounders(self):
        model = EMTRegressor(p=3, k=2, d_model=16, n_heads=2, n_layers=1)
        X = torch.randn(8, 3)
        C = torch.randn(8, 2)
        y = model(X, C)
        assert y.shape == (8,)

    def test_predict_numpy(self):
        model = EMTRegressor(p=3, k=0, d_model=16, n_heads=2, n_layers=1)
        X = np.random.randn(8, 3).astype(np.float32)
        y = model.predict(X, None, device="cpu")
        assert y.shape == (8,)

    def test_predict_components_keys(self):
        model = EMTRegressor(p=3, k=0, d_model=16, n_heads=2, n_layers=1)
        X = np.random.randn(8, 3).astype(np.float32)
        comps = model.predict_components(X, None, device="cpu")
        expected_keys = {
            "token_effects", "pairwise_score", "mix_gate", "anchor_gate",
            "y_add", "y_pair", "y_global", "y_mixture", "y_cross",
            "y_confounder", "y_anchor_prior", "y_bias", "y_total",
            "attention_rollout_mean",
        }
        assert expected_keys.issubset(set(comps.keys()))

    def test_attention_rollout_shape(self):
        model = EMTRegressor(p=5, k=0, d_model=16, n_heads=2, n_layers=2)
        X = torch.randn(8, 5)
        rollout = model.attention_mean(X)
        assert rollout.shape == (5, 5)
        # Should be symmetric
        assert torch.allclose(rollout, rollout.T, atol=1e-5)

    def test_token_effect_shape(self):
        model = EMTRegressor(p=4, k=0, d_model=16, n_heads=2, n_layers=1)
        X = torch.randn(8, 4)
        eff = model.token_effect_mean(X)
        assert eff.shape == (4,)

    def test_pairwise_effect_shape(self):
        model = EMTRegressor(p=4, k=0, d_model=16, n_heads=2, n_layers=1)
        X = torch.randn(8, 4)
        pw = model.pairwise_effect_mean(X)
        assert pw.shape == (4, 4)
        assert torch.allclose(pw, pw.T, atol=1e-5)

    def test_gradient_flows(self):
        model = EMTRegressor(p=3, k=0, d_model=16, n_heads=2, n_layers=1)
        X = torch.randn(4, 3, requires_grad=True)
        y = model(X)
        y.sum().backward()
        assert X.grad is not None

    def test_auxiliary_loss_returns_scalar(self):
        model = EMTRegressor(
            p=3, k=0, d_model=16, n_heads=2, n_layers=1,
            attention_l1_weight=0.01, gate_l1_weight=0.01,
            pairwise_l1_weight=0.01,
        )
        model.train()
        X = torch.randn(4, 3)
        _ = model(X)
        aux = model.auxiliary_loss(X)
        assert aux.ndim == 0

    def test_descriptor_matrix(self):
        desc = torch.randn(3, 4)
        model = EMTRegressor(
            p=3, k=0, d_model=16, n_heads=2, n_layers=1,
            descriptor_matrix=desc,
        )
        X = torch.randn(8, 3)
        y = model(X)
        assert y.shape == (8,)
        assert model.descriptor_dim == 4

    def test_vsn_gate(self):
        model = EMTRegressor(
            p=3, k=0, d_model=16, n_heads=2, n_layers=1,
            use_vsn=True, vsn_hidden=8,
        )
        X = torch.randn(8, 3)
        y = model(X)
        assert y.shape == (8,)

    def test_cross_attention_requires_confounders(self):
        model = EMTRegressor(
            p=3, k=2, d_model=16, n_heads=2, n_layers=1,
            use_cross_attention=True,
        )
        X = torch.randn(4, 3)
        C = torch.randn(4, 2)
        y = model(X, C)
        assert y.shape == (4,)

    def test_cls_disabled(self):
        model = EMTRegressor(
            p=3, k=0, d_model=16, n_heads=2, n_layers=1,
            use_cls_token=False,
        )
        X = torch.randn(4, 3)
        y = model(X)
        assert y.shape == (4,)

    def test_d_model_divisibility_check(self):
        with pytest.raises(ValueError, match="divisible"):
            EMTRegressor(p=3, k=0, d_model=15, n_heads=4, n_layers=1)

    def test_wrong_X_shape(self):
        model = EMTRegressor(p=3, k=0, d_model=16, n_heads=2, n_layers=1)
        with pytest.raises(ValueError):
            model(torch.randn(4, 5))

    def test_anchor_prior(self):
        model = EMTRegressor(
            p=3, k=0, d_model=16, n_heads=2, n_layers=1,
            use_anchor_gate=True, anchor_gate_hidden=8,
        )
        X = torch.randn(4, 3)
        anchor = torch.randn(4)
        y = model(X, anchor_prior=anchor)
        assert y.shape == (4,)

    def test_monotonicity_loss(self):
        model = EMTRegressor(
            p=3, k=0, d_model=16, n_heads=2, n_layers=1,
            monotonicity_weight=0.1,
        )
        model.train()
        X = torch.randn(4, 3)
        _ = model(X)
        aux = model.auxiliary_loss(X)
        assert aux.ndim == 0
        assert aux.item() >= 0.0

    def test_drop_path_and_layerscale(self):
        model = EMTRegressor(
            p=3, k=0, d_model=16, n_heads=2, n_layers=2,
            drop_path_rate=0.2, layer_scale_init=0.1,
        )
        X = torch.randn(8, 3)
        y = model(X)
        assert y.shape == (8,)

    def test_invalid_drop_path_raises(self):
        with pytest.raises(ValueError, match="drop_path_rate"):
            EMTRegressor(p=3, k=0, d_model=16, n_heads=2, n_layers=1, drop_path_rate=1.0)


# ---------------------------------------------------------------------------
# Training functions
# ---------------------------------------------------------------------------
class TestTraining:
    def test_train_deepmix_basic(self):
        model = DeepMixRegressor(p=3, k=0, hidden_dim=16)
        X = np.random.randn(50, 3).astype(np.float32)
        y = X @ np.array([1.0, 0.5, -0.3]) + np.random.randn(50).astype(np.float32) * 0.1
        cfg = TrainConfig(epochs=5, lr=1e-3, batch_size=32, device="cpu")
        history = train_deepmix(model, X_train=X, C_train=None, y_train=y, cfg=cfg)
        assert len(history) == 5
        assert "mse_train" in history[-1]

    def test_train_early_stopping(self):
        model = DeepMixRegressor(p=3, k=0, hidden_dim=16)
        X = np.random.randn(80, 3).astype(np.float32)
        y = X @ np.array([1.0, 0.5, -0.3]) + np.random.randn(80).astype(np.float32) * 0.1
        cfg = TrainConfig(epochs=50, lr=1e-3, batch_size=32, device="cpu")
        result = train_deepmix_early_stopping(
            model,
            X_train=X[:60], C_train=None, y_train=y[:60],
            X_val=X[60:], C_val=None, y_val=y[60:],
            sample_weight_train=None, sample_weight_val=None,
            cfg=cfg, patience=10,
        )
        assert "best_epoch" in result
        assert "best_metric" in result
        assert result["best_epoch"] >= 1
        assert result["ema_enabled"] is False

    def test_train_emt(self):
        model = EMTRegressor(p=3, k=0, d_model=16, n_heads=2, n_layers=1)
        X = np.random.randn(50, 3).astype(np.float32)
        y = X @ np.array([1.0, 0.5, -0.3]) + np.random.randn(50).astype(np.float32) * 0.1
        cfg = TrainConfig(epochs=5, lr=1e-3, batch_size=32, device="cpu")
        result = train_deepmix_early_stopping(
            model,
            X_train=X[:40], C_train=None, y_train=y[:40],
            X_val=X[40:], C_val=None, y_val=y[40:],
            sample_weight_train=None, sample_weight_val=None,
            cfg=cfg, patience=10,
        )
        assert result["best_epoch"] >= 1

    def test_train_with_ema(self):
        model = EMTRegressor(p=3, k=0, d_model=16, n_heads=2, n_layers=1)
        X = np.random.randn(60, 3).astype(np.float32)
        y = X @ np.array([0.8, -0.4, 0.2]) + np.random.randn(60).astype(np.float32) * 0.1
        cfg = TrainConfig(epochs=8, lr=1e-3, batch_size=32, device="cpu", ema_decay=0.99)
        result = train_deepmix_early_stopping(
            model,
            X_train=X[:45], C_train=None, y_train=y[:45],
            X_val=X[45:], C_val=None, y_val=y[45:],
            sample_weight_train=None, sample_weight_val=None,
            cfg=cfg, patience=4,
        )
        assert result["best_epoch"] >= 1
        assert result["ema_enabled"] is True
        assert result["best_source"] in ("model", "ema")

    def test_grad_weights(self):
        model = DeepMixRegressor(p=3, k=0, hidden_dim=16)
        X = np.random.randn(20, 3).astype(np.float32)
        w = grad_weights(model, X=X, C=None, device="cpu")
        assert w.shape == (3,)
        assert np.isclose(w.sum(), 1.0, atol=1e-5) or np.allclose(w, 0.0)


# ---------------------------------------------------------------------------
# Device resolution
# ---------------------------------------------------------------------------
class TestResolveDevice:
    def test_cpu(self):
        assert _resolve_device("cpu") == "cpu"

    def test_auto(self):
        dev = _resolve_device("auto")
        assert dev in ("cpu", "mps", "cuda")

    def test_empty(self):
        dev = _resolve_device("")
        assert dev in ("cpu", "mps", "cuda")

    def test_auto_prefers_cuda_when_available(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        monkeypatch.setattr(torch.backends.mps, "is_built", lambda: True)
        assert _resolve_device("auto") == "cuda"

    def test_cuda_falls_back_to_cpu_when_unavailable(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert _resolve_device("cuda") == "cpu"
        assert _resolve_device("cuda:0") == "cpu"

    def test_cuda_respects_explicit_index_when_available(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        assert _resolve_device("cuda") == "cuda"
        assert _resolve_device("cuda:1") == "cuda:1"
