from __future__ import annotations

import numpy as np

from ._utils import make_confounders_and_exposures


def simulate_s1_linear_additive(
    *,
    n: int = 2000,
    p: int = 10,
    k: int = 3,
    seed: int = 0,
    rho: float = 0.3,
    noise_sd: float = 1.0,
    train_frac: float = 0.8,
) -> dict:
    """
    S1: linear additive, same direction (all positive exposure effects).

    Data generating process:
      C ~ N(0, I_k)
      Z ~ MVN(0, Sigma(rho))   (correlated exposures)
      X = Z + C A              (confounding)
      y = X beta + C gamma + eps

    Returns dict with train/test splits and truth.
    """
    X, C, rng = make_confounders_and_exposures(n=n, p=p, k=k, seed=seed, rho=rho, confound_strength=0.4)

    beta = rng.uniform(0.2, 0.6, size=(p,)).astype(float)  # all positive
    gamma = rng.uniform(-0.5, 0.5, size=(k,)).astype(float) if k else np.zeros((0,), dtype=float)
    eps = rng.normal(scale=float(noise_sd), size=(n,)).astype(float)
    y = X @ beta + C @ gamma + eps

    perm = rng.permutation(n)
    n_tr = int(round(train_frac * n))
    tr_idx = perm[:n_tr]
    te_idx = perm[n_tr:]

    return {
        "train": {"X": X[tr_idx], "C": C[tr_idx], "y": y[tr_idx]},
        "test": {"X": X[te_idx], "C": C[te_idx], "y": y[te_idx]},
        "truth": {"beta_exposures": beta, "beta_confounders": gamma},
    }
