from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _as_2d(a: np.ndarray | None, n: int | None = None) -> np.ndarray:
    if a is None:
        if n is None:
            raise ValueError("n is required when array is None")
        return np.zeros((int(n), 0), dtype=float)
    arr = np.asarray(a, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    if n is not None and arr.shape[0] != n:
        raise ValueError(f"Row mismatch: expected {n}, got {arr.shape[0]}")
    return arr


def _delta_vec(delta: float | np.ndarray, p: int) -> np.ndarray:
    d = np.asarray(delta, dtype=float)
    if d.ndim == 0:
        return np.full((int(p),), float(d), dtype=float)
    if d.ndim == 1 and d.shape[0] == int(p):
        return d.astype(float)
    raise ValueError(f"delta must be scalar or length-{p} vector, got shape {d.shape}")


@dataclass(frozen=True)
class GaussianExposureModel:
    """
    Multivariate Gaussian model for exposures conditional on confounders:
      X | C ~ N(mu(C), Sigma), mu(C) = [1, C] B
    """

    beta: np.ndarray  # shape (k+1, p)
    sigma: np.ndarray  # shape (p, p)
    sigma_inv: np.ndarray  # shape (p, p)

    def conditional_mean(self, C: np.ndarray | None, *, n: int | None = None) -> np.ndarray:
        C2 = _as_2d(C, n=n)
        W = np.concatenate([np.ones((C2.shape[0], 1), dtype=float), C2], axis=1)
        return W @ self.beta


def fit_gaussian_exposure_model(
    *,
    X: np.ndarray,
    C: np.ndarray | None,
    ridge: float = 1e-4,
) -> GaussianExposureModel:
    X2 = _as_2d(X)
    C2 = _as_2d(C, n=X2.shape[0])

    W = np.concatenate([np.ones((X2.shape[0], 1), dtype=float), C2], axis=1)
    beta, *_ = np.linalg.lstsq(W, X2, rcond=None)
    mu = W @ beta
    resid = X2 - mu

    denom = max(1, X2.shape[0] - W.shape[1])
    sigma = (resid.T @ resid) / float(denom)
    sigma = 0.5 * (sigma + sigma.T)
    sigma = sigma + float(ridge) * np.eye(X2.shape[1], dtype=float)
    sigma_inv = np.linalg.inv(sigma)
    return GaussianExposureModel(beta=beta, sigma=sigma, sigma_inv=sigma_inv)


def _log_density_wo_const(
    *,
    model: GaussianExposureModel,
    X: np.ndarray,
    C: np.ndarray | None,
) -> np.ndarray:
    X2 = _as_2d(X)
    mu = model.conditional_mean(C, n=X2.shape[0])
    r = X2 - mu
    quad = np.einsum("ni,ij,nj->n", r, model.sigma_inv, r)
    return -0.5 * quad


def shift_density_ratio(
    *,
    model: GaussianExposureModel,
    X: np.ndarray,
    C: np.ndarray | None,
    delta: float | np.ndarray,
    ratio_clip: float = 100.0,
) -> tuple[np.ndarray, dict[str, float]]:
    X2 = _as_2d(X)
    d = _delta_vec(delta, p=X2.shape[1]).reshape(1, -1)

    log_num = _log_density_wo_const(model=model, X=X2 - d, C=C)
    log_den = _log_density_wo_const(model=model, X=X2, C=C)
    log_r = log_num - log_den

    clip = max(1.0, float(ratio_clip))
    lim = np.log(clip)
    log_r_clip = np.clip(log_r, -lim, lim)
    r = np.exp(log_r_clip)

    diag = {
        "ratio_min": float(np.min(r)),
        "ratio_p01": float(np.quantile(r, 0.01)),
        "ratio_p50": float(np.quantile(r, 0.50)),
        "ratio_p99": float(np.quantile(r, 0.99)),
        "ratio_max": float(np.max(r)),
        "ratio_mean": float(np.mean(r)),
        "ratio_std": float(np.std(r)),
        "ratio_clip": float(clip),
        "ratio_clipped_frac": float(np.mean(log_r != log_r_clip)),
        "ratio_ess": float((np.sum(r) ** 2) / max(1e-12, np.sum(r**2))),
    }
    return r, diag


def estimate_shift_dr(
    *,
    y: np.ndarray,
    X: np.ndarray,
    C: np.ndarray | None,
    q_obs: np.ndarray,
    q_shift: np.ndarray,
    delta: float | np.ndarray,
    ratio_clip: float = 100.0,
    ridge: float = 1e-4,
) -> dict[str, Any]:
    """
    One-step doubly robust estimator for additive shift intervention:

      psi(delta) = E[ Y_{X + delta} ]

    Estimator:
      psi_hat = mean( H(X,C) * (Y - Q(X,C)) + Q(X+delta, C) ),
      H(X,C) = g(X-delta|C) / g(X|C)
    """
    yv = np.asarray(y, dtype=float).reshape(-1)
    q0 = np.asarray(q_obs, dtype=float).reshape(-1)
    qd = np.asarray(q_shift, dtype=float).reshape(-1)
    X2 = _as_2d(X)
    C2 = _as_2d(C, n=X2.shape[0])
    if not (yv.shape[0] == q0.shape[0] == qd.shape[0] == X2.shape[0]):
        raise ValueError("Input length mismatch for y, q_obs, q_shift, X")

    gmod = fit_gaussian_exposure_model(X=X2, C=C2, ridge=float(ridge))
    ratio, ratio_diag = shift_density_ratio(
        model=gmod,
        X=X2,
        C=C2,
        delta=delta,
        ratio_clip=float(ratio_clip),
    )

    plugin_shift_mean = float(np.mean(qd))
    dr_shift_mean = float(np.mean(ratio * (yv - q0) + qd))
    observed_mean = float(np.mean(yv))
    plugin_effect = float(np.mean(qd - q0))
    dr_effect = float(dr_shift_mean - observed_mean)

    # Influence-function based standard error (one-step; no cross-fitting here).
    eif = ratio * (yv - q0) + qd - dr_shift_mean
    dr_shift_se = float(np.std(eif, ddof=1) / np.sqrt(max(1, yv.shape[0])))
    dr_shift_ci95 = [
        float(dr_shift_mean - 1.96 * dr_shift_se),
        float(dr_shift_mean + 1.96 * dr_shift_se),
    ]
    dr_effect_ci95 = [
        float(dr_effect - 1.96 * dr_shift_se),
        float(dr_effect + 1.96 * dr_shift_se),
    ]

    return {
        "plugin_shift_mean": plugin_shift_mean,
        "dr_shift_mean": dr_shift_mean,
        "observed_mean": observed_mean,
        "plugin_effect": plugin_effect,
        "dr_effect": dr_effect,
        "dr_shift_se": dr_shift_se,
        "dr_shift_ci95": dr_shift_ci95,
        "dr_effect_ci95": dr_effect_ci95,
        "ratio_diagnostics": ratio_diag,
    }

