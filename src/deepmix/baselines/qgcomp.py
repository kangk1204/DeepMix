from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ols import fit_ols


def _quantile_edges_1d(x: np.ndarray, q: int) -> np.ndarray:
    if q < 2:
        raise ValueError("q must be >= 2")
    x = np.asarray(x, dtype=float).reshape(-1)
    cuts = np.quantile(x, np.linspace(0.0, 1.0, q + 1))
    # Internal edges only; digitize maps to 0..len(edges)
    edges = cuts[1:-1]
    # Ensure strictly increasing; if many ties, this can shrink q effectively.
    edges = np.unique(edges)
    return edges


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
        # digitize returns 0..len(edges); that's already "quantile index"
        Q[:, j] = np.digitize(X[:, j], edges, right=True).astype(float)
    return Q, edges_by_col


@dataclass(frozen=True)
class QgcompResult:
    q: int
    intercept: float
    beta_exposures: np.ndarray  # shape (p,)
    beta_confounders: np.ndarray  # shape (k,)
    edges_by_exposure: list[np.ndarray]

    @property
    def psi(self) -> float:
        return float(self.beta_exposures.sum())

    @property
    def weights(self) -> np.ndarray:
        psi = self.psi
        if abs(psi) < 1e-12:
            return np.zeros_like(self.beta_exposures)
        return self.beta_exposures / psi

    def predict(self, X: np.ndarray, C: np.ndarray | None = None) -> np.ndarray:
        QX, _ = _quantize(X, self.q, edges_by_col=self.edges_by_exposure)
        feats = QX if C is None else np.concatenate([QX, np.asarray(C, dtype=float)], axis=1)
        coefs = np.concatenate([self.beta_exposures, self.beta_confounders], axis=0)
        return self.intercept + feats @ coefs


def fit_qgcomp(
    *,
    X_train: np.ndarray,
    C_train: np.ndarray | None,
    y_train: np.ndarray,
    sample_weight: np.ndarray | None = None,
    q: int = 4,
) -> QgcompResult:
    """
    Simplified qg-comp baseline:

    1) Quantize exposures into q-tiles using training cutpoints.
    2) Fit linear regression: y ~ sum beta_j * Q(X_j) + confounders + intercept
    3) Mixture effect psi = sum beta_j, weights = beta_j / psi (same-direction case).
    """
    QX_train, edges_by_col = _quantize(X_train, q=q, edges_by_col=None)
    feats_train = QX_train if C_train is None else np.concatenate([QX_train, np.asarray(C_train, dtype=float)], axis=1)
    ols = fit_ols(feats_train, y_train, sample_weight=sample_weight)

    p = X_train.shape[1]
    k = 0 if C_train is None else int(np.asarray(C_train).shape[1])
    beta_expo = ols.coef[:p].copy()
    beta_conf = ols.coef[p : p + k].copy() if k else np.zeros((0,), dtype=float)
    return QgcompResult(
        q=q,
        intercept=ols.intercept,
        beta_exposures=beta_expo,
        beta_confounders=beta_conf,
        edges_by_exposure=edges_by_col,
    )
