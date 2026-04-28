"""Shared tabular helpers — single source of truth for operations that were
historically duplicated across ``deepmix/api.py`` and ``deepmix/benchmark/
baselines.py``.

Two helpers are exposed:

* ``stack_xc(X, C)``: horizontally concatenate exposures ``X`` with
  covariates ``C`` when covariates are non-empty; return ``X`` unchanged
  otherwise. Defensive against ``None``, empty-size, and zero-column
  inputs. Always returns a ``np.ndarray`` of dtype ``float32``.

* ``is_binary_task(y)``: detect two-class ``{0, 1}`` targets. Treats
  all-zeros / all-ones (constant target) as *regression* to avoid sklearn
  single-class crashes.

Both functions are import-stable; call sites in ``api.py`` and
``baselines.py`` delegate here rather than keeping private copies.
"""
from __future__ import annotations

from importlib import metadata
from typing import Any

import numpy as np


def stack_xc(X: Any, C: Any = None) -> np.ndarray:
    """Stack exposures and optional covariates along the feature axis.

    Parameters
    ----------
    X : array-like of shape (n, p)
    C : array-like of shape (n, q), ``None``, or empty

    Returns
    -------
    np.ndarray of shape (n, p + q) as float32.
    """
    X_arr = np.asarray(X, dtype=np.float32)
    if C is None:
        return X_arr
    C_arr = np.asarray(C)
    if C_arr.size == 0:
        return X_arr
    if C_arr.ndim == 2 and C_arr.shape[1] == 0:
        return X_arr
    return np.concatenate([X_arr, C_arr.astype(np.float32)], axis=1)


def is_binary_task(y: Any) -> bool:
    """Detect binary ``{0, 1}`` classification targets.

    Returns ``True`` iff ``np.unique(y)`` has exactly two distinct values
    and both lie in ``{0, 1}``. Constant targets (all zeros / all ones)
    return ``False`` so that downstream code falls into the regression
    branch rather than crashing on single-class logistic regression.
    """
    uniq = np.unique(np.asarray(y))
    return uniq.size == 2 and set(uniq).issubset({0, 1})


def tabpfn_package_version() -> str | None:
    """Return the installed ``tabpfn`` package version, if available."""
    try:
        return metadata.version("tabpfn")
    except metadata.PackageNotFoundError:
        return None


def _major_version(version: str | None) -> int | None:
    if not version:
        return None
    head = version.split(".", 1)[0]
    try:
        return int(head)
    except ValueError:
        return None


def tabpfn_default_context_limit(version: str | None = None) -> int:
    """Best-known default row cap for the installed TabPFN generation.

    The current package in this project is TabPFN 2.5-era (``tabpfn>=6``),
    whose public model card targets up to 50k rows. Older TabPFNv2-era runs
    used a conservative 8k cap in this repo to stay below the 10k context
    setting from the Nature paper.
    """
    version = tabpfn_package_version() if version is None else version
    major = _major_version(version)
    return 50_000 if major is not None and major >= 6 else 8_000


def resolve_tabpfn_subsample(
    n_rows: int,
    requested: int | str | None = "auto",
    *,
    version: str | None = None,
) -> tuple[int, dict[str, Any]]:
    """Resolve a TabPFN context size and return reproducibility metadata.

    ``requested="auto"`` or ``None`` chooses a version-aware cap; integers
    choose an explicit cap; non-positive integers mean "use all available
    rows". The resolved value is always bounded by ``n_rows``.
    """
    n_rows = int(n_rows)
    if n_rows < 0:
        raise ValueError(f"n_rows must be non-negative; got {n_rows}")

    version = tabpfn_package_version() if version is None else version
    default_limit = tabpfn_default_context_limit(version)

    if requested is None or str(requested).lower() == "auto":
        limit = default_limit
        policy = "auto"
    else:
        try:
            limit = int(requested)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "tabpfn_subsample must be an integer, None, or 'auto'; "
                f"got {requested!r}"
            ) from exc
        policy = "all_rows" if limit <= 0 else "explicit"
        if limit <= 0:
            limit = n_rows

    n_fit = min(n_rows, int(limit))
    return n_fit, {
        "package": "tabpfn",
        "package_version": version,
        "requested_subsample": "auto" if requested is None else requested,
        "context_policy": policy,
        "default_context_limit": int(default_limit),
        "resolved_context_limit": int(limit),
        "n_train_rows": n_rows,
        "n_context_rows": int(n_fit),
    }
