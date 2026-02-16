from __future__ import annotations

import numpy as np

from ._utils import make_confounders_and_exposures


def simulate_s4_nonlinear_with_interactions(
    *,
    n: int = 2000,
    p: int = 10,
    k: int = 3,
    seed: int = 0,
    rho: float = 0.3,
    noise_sd: float = 1.0,
    n_interactions: int = 3,
    train_frac: float = 0.8,
) -> dict:
    """
    S4: nonlinear additive + sparse pairwise interactions.

    y = sum_i [a_i x_i + b_i (x_i^2 - 1)] + sum_{(i,j) in S} theta_{ij} x_i x_j + C gamma + eps
    """
    X, C, rng = make_confounders_and_exposures(n=n, p=p, k=k, seed=seed, rho=rho, confound_strength=0.4)

    a = rng.uniform(0.1, 0.5, size=(p,)).astype(float)
    b = rng.uniform(0.1, 0.5, size=(p,)).astype(float)

    # Choose sparse interaction pairs.
    all_pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    if n_interactions > len(all_pairs):
        raise ValueError("n_interactions exceeds number of available pairs")
    sel_idx = rng.choice(len(all_pairs), size=int(n_interactions), replace=False)
    pairs = [all_pairs[int(i)] for i in sel_idx.tolist()]
    theta = rng.uniform(0.3, 0.9, size=(len(pairs),)).astype(float)

    inter = np.zeros((int(n),), dtype=float)
    for (i, j), t in zip(pairs, theta, strict=True):
        inter += float(t) * (X[:, i] * X[:, j])

    gamma = rng.uniform(-0.5, 0.5, size=(k,)).astype(float) if k else np.zeros((0,), dtype=float)
    eps = rng.normal(scale=float(noise_sd), size=(int(n),)).astype(float)
    y = X @ a + ((X**2 - 1.0) @ b) + inter + C @ gamma + eps

    perm = rng.permutation(int(n))
    n_tr = int(round(float(train_frac) * int(n)))
    tr_idx = perm[:n_tr]
    te_idx = perm[n_tr:]

    return {
        "train": {"X": X[tr_idx], "C": C[tr_idx], "y": y[tr_idx]},
        "test": {"X": X[te_idx], "C": C[te_idx], "y": y[te_idx]},
        "truth": {
            "a_linear": a,
            "b_quad": b,
            "interaction_pairs": pairs,
            "interaction_theta": theta,
            "beta_confounders": gamma,
        },
    }

