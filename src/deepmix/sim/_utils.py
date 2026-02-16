from __future__ import annotations

import numpy as np


def toeplitz_cov(p: int, rho: float) -> np.ndarray:
    rho = float(rho)
    if not (-0.99 < rho < 0.99):
        raise ValueError("rho must be in (-0.99, 0.99) for a well-conditioned covariance")
    idx = np.arange(int(p))
    return rho ** np.abs(idx[:, None] - idx[None, :])


def standardize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True) + 1e-12
    return (X - mu) / sd


def make_confounders_and_exposures(
    *,
    n: int,
    p: int,
    k: int,
    seed: int,
    rho: float,
    confound_strength: float = 0.4,
) -> tuple[np.ndarray, np.ndarray, np.random.Generator]:
    """
    Generate (X, C) with correlated exposures and confounding:

      C ~ N(0, I_k)
      Z ~ MVN(0, Sigma(rho))
      X = Z + C A
    """
    rng = np.random.default_rng(int(seed))

    n = int(n)
    p = int(p)
    k = int(k)
    if n <= 10:
        raise ValueError("n too small for a POC")
    if p <= 0:
        raise ValueError("p must be positive")
    if k < 0:
        raise ValueError("k must be >= 0")

    C = rng.normal(size=(n, k)).astype(float) if k else np.zeros((n, 0), dtype=float)
    Sigma = toeplitz_cov(p, rho)
    L = np.linalg.cholesky(Sigma + 1e-6 * np.eye(p))
    Z = (rng.normal(size=(n, p)) @ L.T).astype(float)

    if k:
        A = rng.normal(scale=float(confound_strength), size=(k, p)).astype(float)
        X = Z + C @ A
    else:
        X = Z

    X = standardize(X)
    if k:
        C = standardize(C)
    return X, C, rng

