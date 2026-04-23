"""Smoke test for MetaDistillTrainer (5 tasks, CPU, < 60s)."""
from __future__ import annotations

import pytest
import torch

from deepmix.meta import (
    MetaDistillTrainer,
    SyntheticTaskSampler,
    TabPFNTeacher,
    TaskSamplerConfig,
)
from deepmix.model.deepmix import DeepMix


pytest.importorskip("tabpfn")


def test_distill_smoke(tmp_path):
    cfg = TaskSamplerConfig(p_range=(5, 8), n_range=(150, 250), base_seed=1000)
    sampler = SyntheticTaskSampler(cfg)
    teacher = TabPFNTeacher(cache_dir=str(tmp_path / "cache"), device="cpu")

    # Build a student in "shared" mode.
    # q=0 so we don't need dummy covariates.
    model = DeepMix(
        p=8,
        q=0,
        d_embed=16,
        subnet_hidden=16,
        subnet_layers=2,
        n_heads=2,
        n_encoder_layers=1,
        d_out=16,
        exposure_mode="shared",
        feature_id_dim=4,
        p_max=16,
        task="regression",
    )

    trainer = MetaDistillTrainer(
        model=model,
        teacher=teacher,
        sampler=sampler,
        lr=5e-4,
        device="cpu",
        amp=False,
    )

    losses_before: list[float] = []
    losses_after: list[float] = []
    # 5 tasks
    trainer.pretrain(n_tasks=5, start_task_id=0, progress=False)
    # After a few steps, we should have recorded history
    assert len(trainer.history) >= 3
    # Check loss is finite
    for rec in trainer.history:
        assert torch.isfinite(torch.tensor(rec["loss"]))


def test_load_into(tmp_path):
    """Save a shared-mode model, load it into a fresh instance."""
    model = DeepMix(
        p=6,
        q=0,
        d_embed=8,
        subnet_hidden=8,
        subnet_layers=1,
        n_heads=2,
        n_encoder_layers=1,
        d_out=8,
        exposure_mode="shared",
        feature_id_dim=2,
        p_max=10,
    )
    ckpt = tmp_path / "prior.pt"
    payload = {"state_dict": model.state_dict(), "exposure_mode": "shared"}
    torch.save(payload, ckpt)

    # Load into a fresh matching model
    fresh = DeepMix(
        p=6,
        q=0,
        d_embed=8,
        subnet_hidden=8,
        subnet_layers=1,
        n_heads=2,
        n_encoder_layers=1,
        d_out=8,
        exposure_mode="shared",
        feature_id_dim=2,
        p_max=10,
    )
    info = MetaDistillTrainer.load_into(fresh, str(ckpt), strict=True)
    assert not info["missing"]
    # Outputs should match in eval mode (deterministic gates + no dropout)
    model.eval()
    fresh.eval()
    X = torch.randn(3, 6)
    with torch.no_grad():
        a, _, _ = model(X)
        b, _, _ = fresh(X)
    assert torch.allclose(a, b, atol=1e-5)
