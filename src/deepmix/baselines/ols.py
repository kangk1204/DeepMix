from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OlsResult:
    intercept: float
    coef: np.ndarray  # shape (d,)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.intercept + X @ self.coef


def fit_ols(
    X: np.ndarray,
    y: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
) -> OlsResult:
    """
    Ordinary least squares with an intercept.

    X: (n, d)
    y: (n,)
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    if y.shape[0] != X.shape[0]:
        raise ValueError(f"y length mismatch: X has {X.shape[0]}, y has {y.shape[0]}")

    X1 = np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)
    if sample_weight is None:
        beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    else:
        w = np.asarray(sample_weight, dtype=float).reshape(-1)
        if w.shape[0] != X.shape[0]:
            raise ValueError(f"sample_weight length mismatch: X has {X.shape[0]}, w has {w.shape[0]}")
        if not np.all(np.isfinite(w)):
            raise ValueError("sample_weight must be finite")
        w = np.clip(w, a_min=1e-12, a_max=None)
        sw = np.sqrt(w)
        Xw = X1 * sw[:, None]
        yw = y * sw
        beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    intercept = float(beta[0])
    coef = beta[1:]
    return OlsResult(intercept=intercept, coef=coef)
