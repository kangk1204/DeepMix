"""
Simulation data generators for all 6 benchmark scenarios.

Each function returns:
  {
    "train": {"X": ndarray, "C": ndarray, "y": ndarray},
    "test":  {"X": ndarray, "C": ndarray, "y": ndarray},
    "truth": {...},    # true data-generating parameters
    "scenario": str,
    "exposure_names": list[str],
  }

All exposures X are standardized (mean=0, sd=1).
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _toeplitz_cov(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p)
    return float(rho) ** np.abs(idx[:, None] - idx[None, :])


def _standardize(X: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True) + 1e-12
    return (X - mu) / sd


def _make_X_C(
    n: int,
    p: int,
    k: int,
    rng: np.random.Generator,
    rho: float,
    confound_strength: float = 0.4,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate correlated exposures X and confounders C."""
    C = rng.normal(size=(n, k)).astype(float) if k else np.zeros((n, 0), dtype=float)
    Sigma = _toeplitz_cov(p, rho)
    L = np.linalg.cholesky(Sigma + 1e-6 * np.eye(p))
    Z = (rng.normal(size=(n, p)) @ L.T).astype(float)
    if k:
        A = rng.normal(scale=confound_strength, size=(k, p)).astype(float)
        X = Z + C @ A
    else:
        X = Z
    X = _standardize(X)
    if k:
        C = _standardize(C)
    return X, C


def _split(arrays: list[np.ndarray], n_tr: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    return [a[:n_tr] for a in arrays], [a[n_tr:] for a in arrays]


def _pack(X, C, y, X_te, C_te, y_te, truth, scenario, p, k_active):
    return {
        "train": {"X": X, "C": C, "y": y},
        "test": {"X": X_te, "C": C_te, "y": y_te},
        "truth": truth,
        "scenario": scenario,
        "exposure_names": [f"X{i+1}" for i in range(X.shape[1])],
        "n_active": k_active,
    }


# ---------------------------------------------------------------------------
# S1: Linear additive (WQS-favorable)
#   Y = 0.3*x1 + 0.3*x2 + 0.2*x3 + 0*x4 + ... + 0*x10 + ε
# ---------------------------------------------------------------------------

def simulate_s1_linear(
    *,
    n: int = 2000,
    p: int = 10,
    k: int = 3,
    n_active: int = 3,
    seed: int = 0,
    rho: float = 0.3,
    noise_sd: float = 1.0,
    train_frac: float = 0.8,
) -> dict:
    """S1: Linear mixture — all methods should be competitive."""
    rng = np.random.default_rng(seed)
    X, C = _make_X_C(n, p, k, rng, rho)

    beta = np.zeros(p)
    coeffs = rng.uniform(0.2, 0.6, size=n_active)
    beta[:n_active] = coeffs

    gamma = rng.uniform(-0.5, 0.5, size=(k,)) if k else np.zeros(0)
    eps = rng.normal(scale=noise_sd, size=n)
    y = X @ beta + C @ gamma + eps

    perm = rng.permutation(n)
    X, C, y = X[perm], C[perm], y[perm]
    n_tr = int(round(train_frac * n))
    (X_tr, C_tr, y_tr), (X_te, C_te, y_te) = _split([X, C, y], n_tr)

    truth = {"beta": beta, "gamma": gamma, "active_idx": list(range(n_active))}
    return _pack(X_tr, C_tr, y_tr, X_te, C_te, y_te, truth, "S1_linear", p, n_active)


# ---------------------------------------------------------------------------
# S2: Nonlinear single-exposure effects
#   Y = sin(x1) + x2^2 + log(|x3|+1) + ε
# ---------------------------------------------------------------------------

def simulate_s2_nonlinear_single(
    *,
    n: int = 2000,
    p: int = 10,
    k: int = 3,
    seed: int = 0,
    rho: float = 0.3,
    noise_sd: float = 1.0,
    train_frac: float = 0.8,
) -> dict:
    """S2: Nonlinear single-exposure effects — BKMR and DeepMix should capture; WQS/qgcomp fail."""
    rng = np.random.default_rng(seed)
    X, C = _make_X_C(n, p, k, rng, rho)

    gamma = rng.uniform(-0.5, 0.5, size=(k,)) if k else np.zeros(0)
    eps = rng.normal(scale=noise_sd, size=n)
    y = (
        np.sin(X[:, 0])
        + X[:, 1] ** 2
        + np.log(np.abs(X[:, 2]) + 1.0)
        + C @ gamma
        + eps
    )

    perm = rng.permutation(n)
    X, C, y = X[perm], C[perm], y[perm]
    n_tr = int(round(train_frac * n))
    (X_tr, C_tr, y_tr), (X_te, C_te, y_te) = _split([X, C, y], n_tr)

    truth = {"active_idx": [0, 1, 2], "forms": ["sin(x1)", "x2^2", "log(|x3|+1)"]}
    return _pack(X_tr, C_tr, y_tr, X_te, C_te, y_te, truth, "S2_nonlinear_single", p, 3)


# ---------------------------------------------------------------------------
# S3: Exposure-exposure interactions only
#   Y = x1*x2 + x3*x4 + ε  (no main effects)
# ---------------------------------------------------------------------------

def simulate_s3_interaction_only(
    *,
    n: int = 2000,
    p: int = 10,
    k: int = 3,
    seed: int = 0,
    rho: float = 0.3,
    noise_sd: float = 1.0,
    train_frac: float = 0.8,
) -> dict:
    """S3: Pure interaction effects — DeepMix captures via InteractionNetwork."""
    rng = np.random.default_rng(seed)
    X, C = _make_X_C(n, p, k, rng, rho)

    gamma = rng.uniform(-0.5, 0.5, size=(k,)) if k else np.zeros(0)
    eps = rng.normal(scale=noise_sd, size=n)
    y = X[:, 0] * X[:, 1] + X[:, 2] * X[:, 3] + C @ gamma + eps

    perm = rng.permutation(n)
    X, C, y = X[perm], C[perm], y[perm]
    n_tr = int(round(train_frac * n))
    (X_tr, C_tr, y_tr), (X_te, C_te, y_te) = _split([X, C, y], n_tr)

    truth = {
        "interaction_pairs": [(0, 1), (2, 3)],
        "active_idx": [0, 1, 2, 3],
    }
    return _pack(X_tr, C_tr, y_tr, X_te, C_te, y_te, truth, "S3_interaction_only", p, 4)


# ---------------------------------------------------------------------------
# S4: High-dimensional (p=50, n=1000), 5 truly active exposures
# ---------------------------------------------------------------------------

def simulate_s4_high_dimensional(
    *,
    n: int = 1000,
    p: int = 50,
    k: int = 3,
    k_active: int = 5,
    seed: int = 0,
    rho: float = 0.3,
    noise_sd: float = 1.0,
    train_frac: float = 0.8,
) -> dict:
    """S4: High-dimensional mixture — only k_active exposures are truly active.

    BKMR infeasible at p=50; DeepMix should scale.
    """
    rng = np.random.default_rng(seed)
    X, C = _make_X_C(n, p, k, rng, rho)

    active_idx = rng.choice(p, size=k_active, replace=False).tolist()
    beta = np.zeros(p)
    beta[active_idx] = rng.uniform(0.3, 0.8, size=k_active)

    gamma = rng.uniform(-0.5, 0.5, size=(k,)) if k else np.zeros(0)
    eps = rng.normal(scale=noise_sd, size=n)
    y = X @ beta + C @ gamma + eps

    perm = rng.permutation(n)
    X, C, y = X[perm], C[perm], y[perm]
    n_tr = int(round(train_frac * n))
    (X_tr, C_tr, y_tr), (X_te, C_te, y_te) = _split([X, C, y], n_tr)

    truth = {"beta": beta, "active_idx": sorted(active_idx)}
    return _pack(X_tr, C_tr, y_tr, X_te, C_te, y_te, truth, "S4_high_dim", p, k_active)


# ---------------------------------------------------------------------------
# S5: Correlated exposures (r=0.7 within blocks)
#   Tests whether reconstruction head helps identify representative exposures
# ---------------------------------------------------------------------------

def simulate_s5_correlated(
    *,
    n: int = 2000,
    p: int = 10,
    k: int = 3,
    block_size: int = 3,
    n_active_blocks: int = 2,
    seed: int = 0,
    rho_within: float = 0.7,
    rho_between: float = 0.1,
    noise_sd: float = 1.0,
    train_frac: float = 0.8,
) -> dict:
    """S5: Correlated exposures in blocks — reconstruction head should prefer
    representative exposures within correlated blocks."""
    rng = np.random.default_rng(seed)

    # Build block-structured covariance
    n_blocks = p // block_size + (1 if p % block_size else 0)
    Sigma = np.full((p, p), rho_between)
    for b in range(n_blocks):
        i0 = b * block_size
        i1 = min(i0 + block_size, p)
        Sigma[i0:i1, i0:i1] = rho_within
    np.fill_diagonal(Sigma, 1.0)

    # Ensure PSD
    eigvals = np.linalg.eigvalsh(Sigma)
    if eigvals.min() < 1e-6:
        Sigma += (abs(eigvals.min()) + 1e-4) * np.eye(p)

    L = np.linalg.cholesky(Sigma)
    Z = (rng.normal(size=(n, p)) @ L.T).astype(float)

    C = rng.normal(size=(n, k)).astype(float) if k else np.zeros((n, 0))
    if k:
        A = rng.normal(scale=0.4, size=(k, p)).astype(float)
        X = Z + C @ A
    else:
        X = Z
    X = _standardize(X)
    if k:
        C = _standardize(C)

    # Only first exposure from each active block is truly active
    active_idx = [b * block_size for b in range(n_active_blocks)]
    beta = np.zeros(p)
    beta[active_idx] = rng.uniform(0.4, 0.8, size=len(active_idx))

    gamma = rng.uniform(-0.5, 0.5, size=(k,)) if k else np.zeros(0)
    eps = rng.normal(scale=noise_sd, size=n)
    y = X @ beta + C @ gamma + eps

    perm = rng.permutation(n)
    X, C, y = X[perm], C[perm], y[perm]
    n_tr = int(round(train_frac * n))
    (X_tr, C_tr, y_tr), (X_te, C_te, y_te) = _split([X, C, y], n_tr)

    truth = {
        "beta": beta,
        "active_idx": active_idx,
        "block_size": block_size,
        "rho_within": rho_within,
    }
    return _pack(X_tr, C_tr, y_tr, X_te, C_te, y_te, truth, "S5_correlated", p, len(active_idx))


# ---------------------------------------------------------------------------
# S6: Binary outcome with same exposure structure as S1
# ---------------------------------------------------------------------------

def simulate_s6_binary_outcome(
    *,
    n: int = 2000,
    p: int = 10,
    k: int = 3,
    n_active: int = 3,
    seed: int = 0,
    rho: float = 0.3,
    train_frac: float = 0.8,
) -> dict:
    """S6: Binary outcome (logistic) — tests PredictionHead flexibility."""
    rng = np.random.default_rng(seed)
    X, C = _make_X_C(n, p, k, rng, rho)

    beta = np.zeros(p)
    beta[:n_active] = rng.uniform(0.3, 0.7, size=n_active)
    gamma = rng.uniform(-0.5, 0.5, size=(k,)) if k else np.zeros(0)

    logit = X @ beta + C @ gamma
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.uniform(size=n) < prob).astype(float)

    perm = rng.permutation(n)
    X, C, y = X[perm], C[perm], y[perm]
    n_tr = int(round(train_frac * n))
    (X_tr, C_tr, y_tr), (X_te, C_te, y_te) = _split([X, C, y], n_tr)

    truth = {"beta": beta, "active_idx": list(range(n_active)), "outcome_type": "binary"}
    return _pack(X_tr, C_tr, y_tr, X_te, C_te, y_te, truth, "S6_binary", p, n_active)
