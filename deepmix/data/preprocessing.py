"""
Preprocessing utilities: LOD imputation, log-transform, standardization.
"""

from __future__ import annotations

import numpy as np


def lod_impute(
    x: np.ndarray,
    lod: float | None = None,
    method: str = "lod_sqrt2",
) -> np.ndarray:
    """
    Impute values below the limit of detection (LOD).

    Parameters
    ----------
    x      : 1D array (may contain NaN for missing values)
    lod    : limit of detection value (if None, attempts to auto-detect from data)
    method : "lod_sqrt2" → LOD/√2, "half_lod" → LOD/2, "zero" → 0

    Returns
    -------
    Imputed array (same shape, float).
    """
    x = np.asarray(x, dtype=float).copy()

    if lod is None:
        # Auto-detect: use minimum non-zero observed value as LOD proxy
        pos = x[x > 0] if np.any(x > 0) else np.array([0.01])
        lod = float(pos.min()) if len(pos) > 0 else 0.01

    lod = float(lod)
    if method == "lod_sqrt2":
        fill_val = lod / np.sqrt(2.0)
    elif method == "half_lod":
        fill_val = lod / 2.0
    elif method == "zero":
        fill_val = 0.0
    else:
        raise ValueError(f"Unknown LOD method: {method!r}. Use 'lod_sqrt2', 'half_lod', or 'zero'.")

    # Replace values at or below LOD (and NaN treated as below-LOD)
    below_lod = (x <= lod) | np.isnan(x)
    x[below_lod] = fill_val
    return x


def log_transform(x: np.ndarray, shift: float = 0.0) -> np.ndarray:
    """
    Natural log transform for right-skewed exposure data.

    Parameters
    ----------
    x     : array of positive values
    shift : small constant added before log to handle zeros (default 0).

    Returns
    -------
    log(x + shift)
    """
    x = np.asarray(x, dtype=float)
    if shift == 0.0 and np.any(x <= 0):
        shift = 1e-6
    return np.log(x + shift)


def standardize_exposures(X: np.ndarray) -> np.ndarray:
    """
    Standardize each column to mean=0, sd=1.
    Handles constant columns (sd=0) gracefully.

    Parameters
    ----------
    X : (n, p) array

    Returns
    -------
    X_std : (n, p) standardized array
    """
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)  # avoid division by zero
    return (X - mu) / sd


def apply_survey_weights(
    sample_weights: np.ndarray,
    normalize: bool = True,
) -> np.ndarray:
    """
    Prepare NHANES survey weights for weighted loss computation.

    Parameters
    ----------
    sample_weights : (n,) raw survey weights (e.g., WTMEC2YR)
    normalize      : if True, normalize to sum to 1

    Returns
    -------
    weights : (n,) float array
    """
    w = np.asarray(sample_weights, dtype=float).copy()
    w = np.clip(w, 0, None)
    if normalize:
        w_sum = w.sum()
        if w_sum > 0:
            w /= w_sum
        else:
            w = np.ones(len(w)) / len(w)
    return w
