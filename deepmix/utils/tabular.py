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
