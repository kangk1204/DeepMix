"""
Synthetic tabular task sampler for meta-pretraining.

Extends ``NhanesLikeConfig`` to cover a broader distribution: varying ``p``,
``n``, correlation, sparsity, and response family (linear, quadratic,
interaction, tree-threshold). Each sample is split into context and query
subsets so the distillation trainer can query the TabPFN teacher in an
in-context-learning fashion and train the student on the query.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..benchmark.nhanes_like import _block_cov


@dataclass
class TaskSamplerConfig:
    """Bounds for the synthetic-task distribution."""

    p_range: tuple[int, int] = (4, 40)
    n_range: tuple[int, int] = (200, 2000)
    ctx_frac: float = 0.75  # fraction used as context; rest is query
    n_active_frac_range: tuple[float, float] = (0.1, 0.5)
    rho_within_range: tuple[float, float] = (0.0, 0.8)
    rho_between_range: tuple[float, float] = (0.0, 0.3)
    noise_sd_range: tuple[float, float] = (0.3, 1.5)
    response_families: tuple[str, ...] = ("linear", "quadratic", "interaction", "tree_threshold")
    # Probability of each response family (None → uniform).
    response_weights: tuple[float, ...] | None = None
    p_max: int = 64
    lod_frac_range: tuple[float, float] = (0.0, 0.2)
    # Task-level seed spacing: tasks are generated with seed = base_seed + i.
    base_seed: int = 0


@dataclass
class Task:
    """A single meta-task."""

    X_ctx: np.ndarray  # (n_ctx, p)
    Y_ctx: np.ndarray  # (n_ctx,)
    X_qry: np.ndarray  # (n_qry, p)
    Y_qry: np.ndarray  # (n_qry,)
    meta: dict = field(default_factory=dict)


class SyntheticTaskSampler:
    """
    Draw synthetic regression tasks from the mixture prior.

    Usage
    -----
    >>> sampler = SyntheticTaskSampler(TaskSamplerConfig(p_range=(5, 10)))
    >>> task = sampler.sample_one(task_id=0)
    >>> task.X_ctx.shape, task.Y_ctx.shape
    ((..., p), (...,))
    """

    def __init__(self, cfg: TaskSamplerConfig | None = None) -> None:
        self.cfg = cfg or TaskSamplerConfig()

    # ------------------------------------------------------------------

    def sample_one(self, task_id: int) -> Task:
        """Sample a single task. Deterministic given ``task_id`` + cfg.base_seed."""
        cfg = self.cfg
        seed = int(cfg.base_seed + task_id)
        rng = np.random.default_rng(seed)

        # Sample structural hyperparameters
        p = int(rng.integers(cfg.p_range[0], cfg.p_range[1] + 1))
        n = int(rng.integers(cfg.n_range[0], cfg.n_range[1] + 1))
        rho_within = float(rng.uniform(*cfg.rho_within_range))
        rho_between = float(rng.uniform(*cfg.rho_between_range))
        noise_sd = float(rng.uniform(*cfg.noise_sd_range))
        lod_frac = float(rng.uniform(*cfg.lod_frac_range))
        n_active = max(1, int(round(rng.uniform(*cfg.n_active_frac_range) * p)))

        # Choose response family
        if cfg.response_weights is None:
            family = str(rng.choice(cfg.response_families))
        else:
            family = str(rng.choice(cfg.response_families, p=np.asarray(cfg.response_weights)))

        # Block-correlated exposures
        block_size = max(2, int(rng.integers(2, max(3, p // 2 + 1))))
        block_sizes = tuple([block_size] * max(1, p // block_size))
        Sigma = _block_cov(p, block_sizes, rho_within, rho_between)
        L = np.linalg.cholesky(Sigma)
        Z = rng.normal(size=(n, p)) @ L.T  # (n, p), ~N(0, Sigma)

        # Lognormal-like marginals (exp after standardization)
        scales = rng.uniform(0.4, 1.2, size=p)
        means = rng.uniform(-1.0, 1.5, size=p)
        X_raw = np.exp(Z * scales + means)

        # Left-censor at LOD
        if lod_frac > 0:
            lod = np.quantile(X_raw, lod_frac, axis=0)
            X_raw = np.where(X_raw < lod, lod / np.sqrt(2.0), X_raw)

        # Log-transform + standardize (modeling feature matrix)
        X_log = np.log(X_raw + 1e-6)
        X = (X_log - X_log.mean(axis=0)) / (X_log.std(axis=0) + 1e-12)

        # Active features
        active_idx = np.sort(rng.choice(p, size=n_active, replace=False))

        # Response generation per family
        if family == "linear":
            beta = np.zeros(p)
            beta[active_idx] = rng.uniform(-0.9, 0.9, size=n_active)
            h = X @ beta
        elif family == "quadratic":
            beta_lin = np.zeros(p)
            beta_q = np.zeros(p)
            beta_lin[active_idx] = rng.uniform(-0.6, 0.6, size=n_active)
            beta_q[active_idx] = rng.uniform(0.1, 0.5, size=n_active)
            h = X @ beta_lin + (X**2 - 1.0) @ beta_q
        elif family == "interaction":
            beta_lin = np.zeros(p)
            beta_lin[active_idx] = rng.uniform(-0.6, 0.6, size=n_active)
            # pairwise interactions
            h = X @ beta_lin
            if n_active >= 2:
                pairs_all = [(i, j) for i in active_idx for j in active_idx if i < j]
                if pairs_all:
                    n_pairs = min(3, len(pairs_all))
                    sel = rng.choice(len(pairs_all), size=n_pairs, replace=False)
                    for k in sel:
                        i, j = pairs_all[int(k)]
                        theta = float(rng.uniform(0.15, 0.6))
                        h = h + theta * X[:, i] * X[:, j]
        elif family == "tree_threshold":
            # Tree-like piecewise constant response: sum of sigmoids
            h = np.zeros(n)
            for j in active_idx:
                thr = float(rng.uniform(-1.0, 1.0))
                slope = float(rng.uniform(2.0, 6.0))
                amp = float(rng.uniform(-0.8, 0.8))
                h = h + amp * 1.0 / (1.0 + np.exp(-slope * (X[:, j] - thr)))
        else:
            raise ValueError(f"Unknown response family: {family!r}")

        eps = rng.normal(scale=noise_sd, size=n)
        y = h + eps

        # Standardize y so student/teacher see comparable scales
        y_std = float(y.std() + 1e-12)
        y = (y - y.mean()) / y_std

        # Context / query split
        perm = rng.permutation(n)
        n_ctx = max(10, int(round(cfg.ctx_frac * n)))
        ctx_idx = perm[:n_ctx]
        qry_idx = perm[n_ctx:]

        meta = {
            "task_id": task_id,
            "seed": seed,
            "p": p,
            "n": n,
            "family": family,
            "n_active": n_active,
            "active_idx": active_idx.tolist(),
            "rho_within": rho_within,
            "rho_between": rho_between,
            "noise_sd": noise_sd,
            "n_ctx": n_ctx,
        }

        return Task(
            X_ctx=X[ctx_idx].astype(np.float32),
            Y_ctx=y[ctx_idx].astype(np.float32),
            X_qry=X[qry_idx].astype(np.float32),
            Y_qry=y[qry_idx].astype(np.float32),
            meta=meta,
        )

    def sample_many(self, n_tasks: int, start_task_id: int = 0):
        """Generator that yields ``n_tasks`` tasks."""
        for i in range(n_tasks):
            yield self.sample_one(start_task_id + i)
