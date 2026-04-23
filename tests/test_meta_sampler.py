"""Tests for SyntheticTaskSampler."""
from __future__ import annotations

import numpy as np

from deepmix.meta.task_sampler import SyntheticTaskSampler, TaskSamplerConfig


def test_sample_one_shapes():
    cfg = TaskSamplerConfig(p_range=(5, 10), n_range=(200, 400), base_seed=0)
    sampler = SyntheticTaskSampler(cfg)
    task = sampler.sample_one(task_id=0)
    assert task.X_ctx.ndim == 2 and task.X_qry.ndim == 2
    assert task.Y_ctx.ndim == 1 and task.Y_qry.ndim == 1
    assert task.X_ctx.shape[1] == task.X_qry.shape[1]
    assert task.X_ctx.shape[0] == len(task.Y_ctx)
    assert task.X_qry.shape[0] == len(task.Y_qry)
    assert 200 <= task.X_ctx.shape[0] + task.X_qry.shape[0] <= 400


def test_deterministic_by_seed():
    """Same task_id + base_seed produces identical tasks."""
    cfg = TaskSamplerConfig(p_range=(5, 10), n_range=(200, 400), base_seed=42)
    s1 = SyntheticTaskSampler(cfg)
    s2 = SyntheticTaskSampler(cfg)
    t1 = s1.sample_one(task_id=7)
    t2 = s2.sample_one(task_id=7)
    assert np.array_equal(t1.X_ctx, t2.X_ctx)
    assert np.array_equal(t1.Y_ctx, t2.Y_ctx)
    assert t1.meta == t2.meta


def test_different_task_ids_produce_different_tasks():
    cfg = TaskSamplerConfig(p_range=(5, 10), n_range=(200, 400), base_seed=0)
    sampler = SyntheticTaskSampler(cfg)
    t1 = sampler.sample_one(task_id=0)
    t2 = sampler.sample_one(task_id=1)
    assert not (t1.meta["p"] == t2.meta["p"] and np.array_equal(t1.X_ctx[:5], t2.X_ctx[:5]))


def test_all_response_families_samplable():
    """Each response family produces valid tasks."""
    families = ("linear", "quadratic", "interaction", "tree_threshold")
    seen = set()
    cfg = TaskSamplerConfig(p_range=(6, 12), n_range=(200, 400), base_seed=0)
    sampler = SyntheticTaskSampler(cfg)
    for i in range(120):
        t = sampler.sample_one(task_id=i)
        seen.add(t.meta["family"])
        if seen == set(families):
            break
    assert seen == set(families), f"Missed families: {set(families) - seen}"


def test_sample_many_yields_correct_count():
    cfg = TaskSamplerConfig(p_range=(5, 10), n_range=(200, 300), base_seed=0)
    sampler = SyntheticTaskSampler(cfg)
    tasks = list(sampler.sample_many(n_tasks=5))
    assert len(tasks) == 5
    assert all(t.meta["task_id"] == i for i, t in enumerate(tasks))


def test_y_is_standardized():
    cfg = TaskSamplerConfig(p_range=(5, 10), n_range=(500, 500), base_seed=0)
    sampler = SyntheticTaskSampler(cfg)
    t = sampler.sample_one(task_id=0)
    y_all = np.concatenate([t.Y_ctx, t.Y_qry])
    # y was standardized at sampling time; mean ≈ 0, std ≈ 1
    assert abs(y_all.mean()) < 1e-5
    assert abs(y_all.std() - 1.0) < 1e-5
