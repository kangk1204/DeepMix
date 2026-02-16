from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ols import fit_ols


def _quantile_edges_1d(x: np.ndarray, q: int) -> np.ndarray:
    if q < 2:
        raise ValueError("q must be >= 2")
    x = np.asarray(x, dtype=float).reshape(-1)
    cuts = np.quantile(x, np.linspace(0.0, 1.0, q + 1))
    return np.unique(cuts[1:-1])


def _quantize(X: np.ndarray, q: int, edges_by_col: list[np.ndarray] | None = None) -> tuple[np.ndarray, list[np.ndarray]]:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    n, p = X.shape
    if edges_by_col is None:
        edges_by_col = [_quantile_edges_1d(X[:, j], q) for j in range(p)]
    if len(edges_by_col) != p:
        raise ValueError("edges_by_col length mismatch")
    Q = np.empty((n, p), dtype=float)
    for j, edges in enumerate(edges_by_col):
        Q[:, j] = np.digitize(X[:, j], edges, right=True).astype(float)
    return Q, edges_by_col


@dataclass(frozen=True)
class WqsResult:
    q: int
    direction: str
    intercept: float
    psi: float
    weights: np.ndarray  # shape (p,), sum=1
    beta_confounders: np.ndarray  # shape (k,)
    edges_by_exposure: list[np.ndarray]

    def predict(self, X: np.ndarray, C: np.ndarray | None = None) -> np.ndarray:
        QX, _ = _quantize(X, self.q, edges_by_col=self.edges_by_exposure)
        idx = QX @ self.weights
        if C is None:
            return self.intercept + self.psi * idx
        return self.intercept + self.psi * idx + np.asarray(C, dtype=float) @ self.beta_confounders

    @property
    def beta_exposures(self) -> np.ndarray:
        return self.psi * self.weights


def fit_wqs(
    *,
    X_train: np.ndarray,
    C_train: np.ndarray | None,
    y_train: np.ndarray,
    sample_weight: np.ndarray | None = None,
    q: int = 4,
    direction: str = "auto",
) -> WqsResult:
    """
    Simplified WQS baseline.

    1) Quantize exposures into q-tiles.
    2) Determine a directional weight vector from quantized OLS betas.
    3) Build WQS index = sum_j w_j * Q(X_j).
    4) Fit y ~ psi * WQS_index + confounders + intercept.
    """
    if direction not in ("auto", "positive", "negative"):
        raise ValueError("direction must be one of: auto, positive, negative")

    QX_train, edges_by_col = _quantize(X_train, q=q, edges_by_col=None)
    feats_train = QX_train if C_train is None else np.concatenate([QX_train, np.asarray(C_train, dtype=float)], axis=1)
    ols0 = fit_ols(feats_train, y_train, sample_weight=sample_weight)

    p = int(X_train.shape[1])
    k = 0 if C_train is None else int(np.asarray(C_train).shape[1])
    beta_expo0 = ols0.coef[:p].copy()

    if direction == "auto":
        pos_mass = float(np.clip(beta_expo0, a_min=0.0, a_max=None).sum())
        neg_mass = float(np.clip(-beta_expo0, a_min=0.0, a_max=None).sum())
        direction = "positive" if pos_mass >= neg_mass else "negative"

    if direction == "positive":
        w_raw = np.clip(beta_expo0, a_min=0.0, a_max=None)
    else:
        w_raw = np.clip(-beta_expo0, a_min=0.0, a_max=None)

    s = float(w_raw.sum())
    if s <= 0:
        w = np.full((p,), 1.0 / p, dtype=float)
    else:
        w = (w_raw / s).astype(float)

    wqs_idx = QX_train @ w
    feats2 = wqs_idx.reshape(-1, 1) if C_train is None else np.concatenate([wqs_idx.reshape(-1, 1), np.asarray(C_train, dtype=float)], axis=1)
    ols2 = fit_ols(feats2, y_train, sample_weight=sample_weight)

    psi = float(ols2.coef[0])
    beta_conf = ols2.coef[1 : 1 + k].copy() if k else np.zeros((0,), dtype=float)
    return WqsResult(
        q=int(q),
        direction=str(direction),
        intercept=float(ols2.intercept),
        psi=psi,
        weights=w,
        beta_confounders=beta_conf,
        edges_by_exposure=edges_by_col,
    )

