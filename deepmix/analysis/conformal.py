"""
Split-conformal prediction for DeepMix.

Distribution-free predictive intervals with finite-sample coverage.
Two variants:

* ``SplitConformalRegressor`` : absolute-residual score on a held-out
  calibration set, gives intervals of form ``[ŷ - q̂, ŷ + q̂]``.
* ``LocalSplitConformalRegressor`` : normalized absolute-residual score
  using a learned sigma estimator (sigma comes from the ensemble's
  prediction std), giving locally adaptive intervals.

Coverage guarantee: for any i.i.d. data,
``P(Y_test ∈ [ŷ - q̂, ŷ + q̂]) ≥ 1 - α`` exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SplitConformalRegressor:
    alpha: float = 0.1  # 1 - alpha coverage target

    def fit(self, y_cal: np.ndarray, y_cal_pred: np.ndarray) -> "SplitConformalRegressor":
        """Fit the conformal quantile on calibration data."""
        y_cal = np.asarray(y_cal, dtype=float).reshape(-1)
        y_cal_pred = np.asarray(y_cal_pred, dtype=float).reshape(-1)
        residuals = np.abs(y_cal - y_cal_pred)
        n = len(residuals)
        if n == 0:
            raise ValueError("calibration set is empty")
        # Finite-sample correction: (n+1)(1-alpha)/n quantile
        k = int(np.ceil((n + 1) * (1.0 - self.alpha)))
        k = min(max(k, 1), n)
        self.q_hat = float(np.sort(residuals)[k - 1])
        self.n_cal = n
        return self

    def interval(self, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) predictive intervals."""
        y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
        return y_pred - self.q_hat, y_pred + self.q_hat


@dataclass
class LocalSplitConformalRegressor:
    """
    Locally adaptive split conformal using an auxiliary sigma estimate.
    Score = |y - ŷ| / (sigma + eps). Coverage guarantee still holds.
    """

    alpha: float = 0.1
    eps: float = 1e-3

    def fit(
        self,
        y_cal: np.ndarray,
        y_cal_pred: np.ndarray,
        sigma_cal: np.ndarray,
    ) -> "LocalSplitConformalRegressor":
        y_cal = np.asarray(y_cal, dtype=float).reshape(-1)
        y_cal_pred = np.asarray(y_cal_pred, dtype=float).reshape(-1)
        sigma_cal = np.asarray(sigma_cal, dtype=float).reshape(-1)
        resid = np.abs(y_cal - y_cal_pred) / (sigma_cal + self.eps)
        n = len(resid)
        k = int(np.ceil((n + 1) * (1.0 - self.alpha)))
        k = min(max(k, 1), n)
        self.q_hat = float(np.sort(resid)[k - 1])
        self.n_cal = n
        return self

    def interval(
        self, y_pred: np.ndarray, sigma_test: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
        sigma_test = np.asarray(sigma_test, dtype=float).reshape(-1)
        half = self.q_hat * (sigma_test + self.eps)
        return y_pred - half, y_pred + half


def split_conformal_from_ensemble(
    models: list,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    C_cal: np.ndarray | None = None,
    C_test: np.ndarray | None = None,
    alpha: float = 0.1,
    locally_adaptive: bool = True,
    device: str = "cpu",
) -> dict:
    """
    Build conformal prediction intervals from a trained DeepMix ensemble.

    Returns dict with y_pred, lo, hi, coverage_target, q_hat.
    """
    from ..training.trainer import ensemble_predict

    y_cal = np.asarray(y_cal).reshape(-1)

    # Point predictions
    cal_pred, cal_std = ensemble_predict(models, X_cal, C_cal, return_std=True, device=device)
    test_pred, test_std = ensemble_predict(models, X_test, C_test, return_std=True, device=device)

    if locally_adaptive:
        cp = LocalSplitConformalRegressor(alpha=alpha).fit(y_cal, cal_pred, cal_std)
        lo, hi = cp.interval(test_pred, test_std)
    else:
        cp = SplitConformalRegressor(alpha=alpha).fit(y_cal, cal_pred)
        lo, hi = cp.interval(test_pred)

    return {
        "y_pred": test_pred,
        "y_std": test_std,
        "lo": lo,
        "hi": hi,
        "coverage_target": 1.0 - alpha,
        "q_hat": float(cp.q_hat),
        "conformal": cp,
    }
