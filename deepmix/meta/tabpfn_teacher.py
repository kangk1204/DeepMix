"""
TabPFN teacher wrapper with disk cache.

Given a :class:`Task`, queries TabPFN in-context to predict the query set.
Caches the teacher's outputs on disk so that the distillation trainer can
iterate over the same tasks without paying the TabPFN cost more than once.
"""

from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from .task_sampler import Task

# TabPFN needs this env var for scipy array API compatibility (set at import time).
os.environ.setdefault("SCIPY_ARRAY_API", "1")


def _task_key(task: Task) -> str:
    """Stable hash for a task, used as cache filename."""
    payload = {
        "X_ctx": task.X_ctx.tobytes(),
        "Y_ctx": task.Y_ctx.tobytes(),
        "X_qry": task.X_qry.tobytes(),
        "meta": {k: v for k, v in task.meta.items() if k in {"task_id", "seed", "family"}},
    }
    blob = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    return hashlib.sha1(blob).hexdigest()


class TabPFNTeacher:
    """
    Wraps a single TabPFN regressor, queries it on tasks, and optionally
    caches the ``(mean, logvar)`` teacher outputs by task hash.

    Parameters
    ----------
    device : str
        "cuda" or "cpu". Defaults to cuda if available.
    cache_dir : str | Path | None
        Directory to cache teacher outputs. ``None`` disables caching.
    max_context : int
        TabPFN v2's soft ICL context budget; tasks with ``n_ctx`` larger
        than this will be sub-sampled (deterministic, seeded).
    ignore_pretraining_limits : bool
        Forwarded to TabPFN.
    """

    def __init__(
        self,
        device: str | None = None,
        cache_dir: str | Path | None = "cache/tabpfn_teacher",
        max_context: int = 8000,
        ignore_pretraining_limits: bool = True,
    ) -> None:
        if device is None:
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        self.device = str(device)
        self.max_context = int(max_context)
        self.ignore_pretraining_limits = bool(ignore_pretraining_limits)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------

    def _cache_path(self, key: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{key}.npz"

    def _load_cached(self, key: str) -> dict[str, np.ndarray] | None:
        path = self._cache_path(key)
        if path is None or not path.exists():
            return None
        with np.load(path) as z:
            return {k: z[k] for k in z.files}

    def _save_cached(self, key: str, data: dict[str, np.ndarray]) -> None:
        path = self._cache_path(key)
        if path is None:
            return
        np.savez_compressed(path, **data)

    # ------------------------------------------------------------------

    def teach(self, task: Task) -> dict[str, np.ndarray]:
        """
        Run TabPFN on ``(task.X_ctx, task.Y_ctx)`` and predict on
        ``task.X_qry``. Returns ``{"mean": (n_qry,), "std": (n_qry,)}``.
        """
        key = _task_key(task)
        cached = self._load_cached(key)
        if cached is not None:
            return cached

        # Subsample context if it exceeds TabPFN's limit
        X_ctx, Y_ctx = task.X_ctx, task.Y_ctx
        if len(X_ctx) > self.max_context:
            rng = np.random.default_rng(int(task.meta.get("seed", 0)))
            idx = rng.choice(len(X_ctx), size=self.max_context, replace=False)
            X_ctx = X_ctx[idx]
            Y_ctx = Y_ctx[idx]

        # Lazy import so the package can be imported without tabpfn installed
        from tabpfn import TabPFNRegressor

        model = TabPFNRegressor(
            device=self.device,
            ignore_pretraining_limits=self.ignore_pretraining_limits,
        )
        model.fit(X_ctx, Y_ctx)
        # TabPFNRegressor.predict returns mean; use output_type="quantiles" to
        # get a proxy for std (via the 2.5/97.5 quantile spread).
        mean = np.asarray(model.predict(task.X_qry), dtype=np.float32)

        # Best-effort std estimate via quantiles (TabPFN v2 supports this).
        try:
            q = model.predict(task.X_qry, output_type="quantiles", quantiles=[0.025, 0.975])
            # Approximate Gaussian std from 95% interval half-width.
            q = np.asarray(q, dtype=np.float32)
            if q.ndim == 2 and q.shape[0] == 2:
                lo, hi = q[0], q[1]
            else:
                lo, hi = q[..., 0], q[..., 1]
            std = np.asarray((hi - lo) / (2 * 1.96), dtype=np.float32)
            std = np.clip(std, 1e-3, None)
        except Exception:
            # Fallback: unit std (distillation will still work but lose variance info)
            std = np.ones_like(mean, dtype=np.float32)

        data = {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}
        self._save_cached(key, data)
        return data
