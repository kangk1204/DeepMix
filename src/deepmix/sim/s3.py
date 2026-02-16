from __future__ import annotations

import numpy as np

from ._utils import make_confounders_and_exposures


def simulate_s3_nonlinear_additive(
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
    S3: nonlinear additive (quadratic), no interactions.

    y = sum_i [a_i x_i + b_i (x_i^2 - 1)] + C gamma + eps
    where X is standardized so E[x_i] ~ 0 and E[x_i^2 - 1] ~ 0.
    """
    X, C, rng = make_confounders_and_exposures(n=n, p=p, k=k, seed=seed, rho=rho, confound_strength=0.4)

    a = rng.uniform(0.1, 0.5, size=(p,)).astype(float)
    b = rng.uniform(0.1, 0.5, size=(p,)).astype(float)
    gamma = rng.uniform(-0.5, 0.5, size=(k,)).astype(float) if k else np.zeros((0,), dtype=float)
    eps = rng.normal(scale=float(noise_sd), size=(int(n),)).astype(float)
    y = X @ a + ((X**2 - 1.0) @ b) + C @ gamma + eps

    perm = rng.permutation(int(n))
    n_tr = int(round(float(train_frac) * int(n)))
    tr_idx = perm[:n_tr]
    te_idx = perm[n_tr:]

    return {
        "train": {"X": X[tr_idx], "C": C[tr_idx], "y": y[tr_idx]},
        "test": {"X": X[te_idx], "C": C[te_idx], "y": y[te_idx]},
        "truth": {"a_linear": a, "b_quad": b, "beta_confounders": gamma},
    }

