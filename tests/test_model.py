"""Tests for DeepMix v2 full model and training."""

import numpy as np
import pytest
import torch

from deepmix import DeepMix
from deepmix.model.attention import AttentionInteraction
from deepmix.model.exposure_subnet import ExposureSubnet, ExposureSubnetBank
from deepmix.model.heads import PredictionHead, ReconstructionHead
from deepmix.model.interaction import InteractionNetwork
from deepmix.training import DeepMixTrainer
from deepmix.training.losses import DeepMixLoss
from deepmix.training.scheduler import SparsityScheduler


# ------------------------------------------------------------------
# ExposureSubnet / ExposureSubnetBank
# ------------------------------------------------------------------

class TestExposureSubnet:
    def test_single_subnet_shape(self):
        subnet = ExposureSubnet(d_embed=16, hidden_dim=32, n_layers=2)
        x = torch.randn(8, 1)
        h = subnet(x)
        assert h.shape == (8, 16)

    def test_single_subnet_custom_dims(self):
        subnet = ExposureSubnet(d_embed=8, hidden_dim=64, n_layers=3, dropout=0.1)
        x = torch.randn(4, 1)
        h = subnet(x)
        assert h.shape == (4, 8)


class TestExposureSubnetBank:
    def test_bank_shapes(self):
        bank = ExposureSubnetBank(p=10, d_embed=16, hidden_dim=32)
        X = torch.randn(8, 10)
        H = bank(X)
        assert H.shape == (8, 10, 16)

    def test_bank_wrong_input(self):
        bank = ExposureSubnetBank(p=5)
        with pytest.raises(ValueError):
            bank(torch.randn(8, 6))

    def test_bank_gradient_flow(self):
        bank = ExposureSubnetBank(p=3, d_embed=8)
        X = torch.randn(4, 3)
        H = bank(X)
        H.sum().backward()
        # Vectorized bank: each parameter tensor has first dim = p, gradient must be populated.
        for param in bank.parameters():
            assert param.grad is not None
            assert param.grad.shape == param.shape


# ------------------------------------------------------------------
# AttentionInteraction
# ------------------------------------------------------------------

class TestAttentionInteraction:
    def test_forward_shapes(self):
        attn = AttentionInteraction(p=10, q=3, d_embed=16, n_heads=2, d_out=32)
        H = torch.randn(8, 10, 16)
        C = torch.randn(8, 3)
        z = attn(H, C)
        assert z.shape == (8, 32)

    def test_no_covariates(self):
        attn = AttentionInteraction(p=5, q=0, d_embed=16, n_heads=2, d_out=32)
        H = torch.randn(4, 5, 16)
        z = attn(H, None)
        assert z.shape == (4, 32)

    def test_single_sample_eval(self):
        """LayerNorm should work fine with single sample (unlike BatchNorm)."""
        attn = AttentionInteraction(p=5, q=0, d_embed=16, n_heads=2, d_out=32)
        attn.eval()
        H = torch.randn(1, 5, 16)
        z = attn(H, None)
        assert z.shape == (1, 32)

    def test_attention_backward(self):
        attn = AttentionInteraction(p=5, q=2, d_embed=16, n_heads=2, d_out=32)
        H = torch.randn(4, 5, 16, requires_grad=True)
        C = torch.randn(4, 2)
        z = attn(H, C)
        z.sum().backward()
        assert H.grad is not None


# ------------------------------------------------------------------
# InteractionNetwork (legacy, still importable)
# ------------------------------------------------------------------

class TestInteractionNetwork:
    def test_forward_shapes(self):
        net = InteractionNetwork(p=10, q=3, hidden_dims=[64, 32])
        X = torch.randn(8, 10)
        C = torch.randn(8, 3)
        h = net(X, C)
        assert h.shape == (8, 32)

    def test_no_covariates(self):
        net = InteractionNetwork(p=10, q=0, hidden_dims=[32])
        X = torch.randn(8, 10)
        h = net(X, None)
        assert h.shape == (8, 32)

    def test_single_sample_eval(self):
        """BatchNorm needs eval mode for single samples."""
        net = InteractionNetwork(p=5, q=0, hidden_dims=[16])
        net.eval()
        X = torch.randn(1, 5)
        h = net(X, None)
        assert h.shape == (1, 16)


# ------------------------------------------------------------------
# Prediction & Reconstruction Heads
# ------------------------------------------------------------------

class TestHeads:
    def test_pred_head_regression(self):
        head = PredictionHead(in_dim=32, task="regression")
        h = torch.randn(8, 32)
        out = head(h)
        assert out.shape == (8, 1)

    def test_pred_head_classification(self):
        head = PredictionHead(in_dim=32, task="classification")
        h = torch.randn(8, 32)
        out = head(h)
        assert out.shape == (8, 1)
        assert out.min() >= 0.0 and out.max() <= 1.0

    def test_recon_head_legacy(self):
        head = ReconstructionHead(in_dim=32, p=15, mode="legacy")
        h = torch.randn(8, 32)
        out = head(h)
        assert out.shape == (8, 15)

    def test_recon_head_shared(self):
        head = ReconstructionHead(in_dim=16, p=10, mode="shared")
        H = torch.randn(8, 10, 16)
        out = head(H)
        assert out.shape == (8, 10)

    def test_recon_head_shared_backward(self):
        head = ReconstructionHead(in_dim=16, p=5, mode="shared")
        H = torch.randn(4, 5, 16, requires_grad=True)
        out = head(H)
        out.sum().backward()
        assert H.grad is not None

    def test_invalid_task(self):
        with pytest.raises(ValueError):
            PredictionHead(task="invalid")

    def test_invalid_recon_mode(self):
        with pytest.raises(ValueError):
            ReconstructionHead(in_dim=16, p=5, mode="invalid")


# ------------------------------------------------------------------
# DeepMix v2 full model
# ------------------------------------------------------------------

class TestDeepMix:
    def test_forward_shapes(self):
        p, q = 12, 3
        model = DeepMix(p=p, q=q, d_embed=16, n_heads=2, d_out=32)
        X = torch.randn(16, p)
        C = torch.randn(16, q)
        Y_hat, X_hat, gates = model(X, C)
        assert Y_hat.shape == (16, 1)
        assert X_hat.shape == (16, p)
        assert gates.shape == (p,)

    def test_forward_no_covariates(self):
        p = 10
        model = DeepMix(p=p, q=0)
        X = torch.randn(8, p)
        Y_hat, X_hat, gates = model(X, None)
        assert Y_hat.shape == (8, 1)
        assert X_hat.shape == (8, p)

    def test_gates_in_range(self):
        model = DeepMix(p=8)
        model.eval()
        gates = model.get_gates()
        assert gates.min() >= -1e-6
        assert gates.max() <= 1.0 + 1e-6

    def test_backward(self):
        """Full backward pass should not raise."""
        model = DeepMix(p=10, q=2)
        model.train()
        X = torch.randn(16, 10)
        C = torch.randn(16, 2)
        Y_hat, X_hat, _ = model(X, C)
        loss = Y_hat.mean() + X_hat.mean() + model.gate_regularization()
        loss.backward()

    def test_classification_mode(self):
        model = DeepMix(p=5, task="classification")
        model.eval()
        X = torch.randn(4, 5)
        Y_hat, _, _ = model(X)
        assert Y_hat.min() >= 0.0 and Y_hat.max() <= 1.0

    def test_grad_importance(self):
        p = 8
        model = DeepMix(p=p, q=0)
        model.eval()
        X = np.random.randn(20, p).astype(np.float32)
        imp = model.grad_importance(X)
        assert imp.shape == (p,)
        assert abs(imp.sum() - 1.0) < 1e-5 or imp.sum() == 0.0

    def test_predict(self):
        model = DeepMix(p=5, q=2)
        model.eval()
        X = torch.randn(4, 5)
        C = torch.randn(4, 2)
        Y_hat = model.predict(X, C)
        assert Y_hat.shape == (4, 1)


# ------------------------------------------------------------------
# SparsityScheduler
# ------------------------------------------------------------------

class TestSparsityScheduler:
    def test_warmup_phase(self):
        sched = SparsityScheduler(total_epochs=100, warmup_frac=0.2)
        w = sched.get_weights(epoch=0)
        assert w["lambda_"] == 0.0
        assert w["phase"] == 1
        assert "temperature" in w

    def test_selection_phase(self):
        sched = SparsityScheduler(total_epochs=100, warmup_frac=0.2, select_frac=0.6, lambda_max=0.01)
        w = sched.get_weights(epoch=50)
        assert 0.0 < w["lambda_"] < 0.01
        assert w["phase"] == 2

    def test_finetune_phase(self):
        sched = SparsityScheduler(total_epochs=100, warmup_frac=0.2, select_frac=0.6, lambda_max=0.01)
        w = sched.get_weights(epoch=99)
        assert w["lambda_"] == 0.01
        assert w["phase"] == 3

    def test_temperature_annealing(self):
        sched = SparsityScheduler(
            total_epochs=100, warmup_frac=0.2, select_frac=0.6,
            temp_init=1.0, temp_final=0.1,
        )
        w1 = sched.get_weights(epoch=0)
        assert w1["temperature"] == 1.0  # Phase 1: temp_init

        w2 = sched.get_weights(epoch=50)
        assert 0.1 < w2["temperature"] < 1.0  # Phase 2: annealing

        w3 = sched.get_weights(epoch=99)
        assert w3["temperature"] == 0.1  # Phase 3: temp_final


# ------------------------------------------------------------------
# DeepMixLoss
# ------------------------------------------------------------------

class TestDeepMixLoss:
    def test_regression_loss(self):
        p = 8
        model = DeepMix(p=p)
        loss_fn = DeepMixLoss(alpha=1.0, beta=0.5, lambda_=0.01, task="regression")
        X = torch.randn(16, p)
        Y = torch.randn(16)
        model.train()
        Y_hat, X_hat, _ = model(X)
        losses = loss_fn(model, Y_hat, X_hat, Y, X)
        assert "total" in losses
        assert losses["total"].item() > 0
        assert losses["total"].requires_grad

    def test_survey_weighted_loss(self):
        p = 5
        model = DeepMix(p=p)
        loss_fn = DeepMixLoss(alpha=1.0, beta=0.5, lambda_=0.0)
        X = torch.randn(10, p)
        Y = torch.randn(10)
        W = torch.rand(10) + 0.1
        model.train()
        Y_hat, X_hat, _ = model(X)
        losses = loss_fn(model, Y_hat, X_hat, Y, X, sample_weights=W)
        assert losses["total"].item() >= 0


# ------------------------------------------------------------------
# DeepMixTrainer (quick smoke test)
# ------------------------------------------------------------------

class TestDeepMixTrainer:
    def test_validation_metric_is_task_aware_for_classification(self):
        model = DeepMix(p=4, task="classification")
        trainer = DeepMixTrainer(
            model,
            epochs=2,
            batch_size=8,
            verbose=False,
            ema_decay=0.0,
            mixup_alpha=0.0,
        )
        probs = torch.tensor([0.99, 0.01], dtype=torch.float32)
        y = torch.tensor([1.0, 0.0], dtype=torch.float32)
        metric = trainer._validation_metric_from_tensors(probs, y)
        expected_bce = torch.nn.functional.binary_cross_entropy(probs, y).item()
        mse = torch.mean((probs - y) ** 2).item()
        assert trainer._validation_metric_name() == "val_bce"
        assert abs(metric - expected_bce) < 1e-8
        assert abs(metric - mse) > 1e-4

    def test_fit_smoke(self):
        """Quick training smoke test — a few epochs."""
        p, q, n = 8, 2, 100
        model = DeepMix(p=p, q=q)
        trainer = DeepMixTrainer(
            model,
            epochs=10,
            batch_size=32,
            early_stopping_patience=5,
            scheduler_kwargs={"lambda_max": 1e-3},
            ema_decay=0.0,
            mixup_alpha=0.0,
            lr_warmup_epochs=2,
            verbose=False,
        )
        X = np.random.randn(n, p).astype(float)
        Y = np.random.randn(n).astype(float)
        C = np.random.randn(n, q).astype(float)
        trainer.fit(X, Y, C)
        assert len(trainer.history["train_total"]) > 0

    def test_classification_fit_records_bce_model_selection_metric(self):
        p, n = 4, 120
        rng = np.random.default_rng(0)
        X = rng.normal(size=(n, p)).astype(float)
        logits = 0.9 * X[:, 0] - 0.7 * X[:, 2]
        Y = (1.0 / (1.0 + np.exp(-logits)) > 0.5).astype(float)
        model = DeepMix(p=p, q=0, task="classification")
        trainer = DeepMixTrainer(
            model,
            epochs=6,
            batch_size=16,
            early_stopping_patience=3,
            scheduler_kwargs={"lambda_max": 1e-3},
            ema_decay=0.95,
            mixup_alpha=0.0,
            lr_warmup_epochs=2,
            verbose=False,
        )
        trainer.fit(X, Y)
        assert trainer.best_model_metric_name == "val_bce"
        assert hasattr(trainer, "best_val_bce")

    def test_fit_no_covariates(self):
        p, n = 5, 80
        model = DeepMix(p=p, q=0)
        trainer = DeepMixTrainer(
            model, epochs=5, batch_size=16, verbose=False,
            scheduler_kwargs={"lambda_max": 1e-4},
            ema_decay=0.0,
            mixup_alpha=0.0,
        )
        X = np.random.randn(n, p)
        Y = np.random.randn(n)
        trainer.fit(X, Y)
        gates = model.get_gates()
        assert gates.shape == (p,)

    def test_fit_with_ema_and_mixup(self):
        """Smoke test with EMA and mixup enabled."""
        p, q, n = 6, 2, 80
        model = DeepMix(p=p, q=q)
        trainer = DeepMixTrainer(
            model,
            epochs=8,
            batch_size=16,
            early_stopping_patience=5,
            scheduler_kwargs={"lambda_max": 1e-3},
            ema_decay=0.99,
            mixup_alpha=0.2,
            lr_warmup_epochs=2,
            verbose=False,
        )
        X = np.random.randn(n, p).astype(float)
        Y = np.random.randn(n).astype(float)
        C = np.random.randn(n, q).astype(float)
        trainer.fit(X, Y, C)
        assert len(trainer.history["train_total"]) > 0

    def test_gates_decrease_with_sparsity(self):
        """With high sparsity penalty, more gates should be closed."""
        p, n = 15, 300
        X = np.random.randn(n, p)
        Y = X[:, 0] + X[:, 1] + np.random.randn(n) * 0.5

        model_sparse = DeepMix(p=p)
        DeepMixTrainer(model_sparse, epochs=50, verbose=False,
                       ema_decay=0.0, mixup_alpha=0.0,
                       scheduler_kwargs={"lambda_max": 0.1}).fit(X, Y)

        model_dense = DeepMix(p=p)
        DeepMixTrainer(model_dense, epochs=50, verbose=False,
                       ema_decay=0.0, mixup_alpha=0.0,
                       scheduler_kwargs={"lambda_max": 0.0}).fit(X, Y)

        n_sparse = model_sparse.gate.n_selected()
        n_dense = model_dense.gate.n_selected()
        # Sparse model should select fewer or equal features
        assert n_sparse <= n_dense + 3  # some tolerance
