"""
Realistic NHANES-like mixture data generator.

Produces synthetic exposure mixtures whose marginal and correlation
structure mimics real environmental cohort studies:

- Lognormal exposure distributions with right-skew (log scale input)
- Block-structured correlation (phthalates, PFAS, metals cluster)
- Left-censored values below the Limit of Detection (LOD)
- Realistic confounder relationships (age / sex / BMI etc.)
- Counteracting effect directions
- Linear, nonlinear, and interaction components controllable

This generator drives the NHANES-style benchmark used for SOTA evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class NhanesLikeConfig:
    """Configuration for NHANES-like simulator."""

    n: int = 2000
    p: int = 18
    q: int = 4  # covariates: age, sex, BMI, smoking
    block_sizes: tuple[int, ...] = (6, 5, 4, 3)  # sum may be < p; remainder independent
    rho_within: float = 0.6
    rho_between: float = 0.15
    n_active: int = 5
    has_linear: bool = True
    has_nonlinear: bool = True
    has_interactions: bool = True
    counteracting: bool = True  # Some active exposures have negative coefficients
    noise_sd: float = 1.0
    lod_frac: float = 0.15  # Fraction of observations below LOD per exposure
    task: str = "regression"  # "regression" or "classification"
    train_frac: float = 0.8
    seed: int = 0


def _block_cov(p: int, block_sizes: tuple[int, ...], rho_within: float, rho_between: float) -> np.ndarray:
    S = np.full((p, p), rho_between, dtype=float)
    idx = 0
    for bs in block_sizes:
        if idx >= p:
            break
        i1 = min(idx + bs, p)
        S[idx:i1, idx:i1] = rho_within
        idx = i1
    np.fill_diagonal(S, 1.0)
    # Ensure PSD
    eigvals = np.linalg.eigvalsh(S)
    if eigvals.min() < 1e-5:
        S += (abs(eigvals.min()) + 1e-4) * np.eye(p)
    return S


def simulate_nhanes_like(cfg: NhanesLikeConfig | None = None, **overrides) -> dict:
    """
    Generate an NHANES-style mixture dataset.

    Output dict keys:
      train/test/all: {"X": (n,p), "C": (n,q), "y": (n,)}
      truth: {"active_idx": list[int], "beta_linear", "beta_quad",
              "interaction_pairs", "true_psi_delta1"}
      names: exposure names, cov_names: covariate names, task: str.

    The X matrix is log-transformed AND standardized so downstream models
    receive a reasonable-looking feature matrix. Raw lognormal values,
    LOD-censored values, and quantile-transformed values are also returned
    as `X_raw`, `X_lod`, and `X_quantile` for baselines that expect them.
    """
    if cfg is None:
        cfg = NhanesLikeConfig()
    if overrides:
        cfg = NhanesLikeConfig(**{**cfg.__dict__, **overrides})

    rng = np.random.default_rng(int(cfg.seed))
    n, p, q = cfg.n, cfg.p, cfg.q

    # ---- Covariates: age (continuous), sex (0/1), BMI (lognormal), smoking (0/1) ----
    age = rng.uniform(18, 80, size=n)
    sex = rng.integers(0, 2, size=n).astype(float)
    bmi = rng.lognormal(mean=np.log(26), sigma=0.18, size=n)
    smoke = rng.integers(0, 2, size=n).astype(float)
    C_raw = np.stack([age, sex, bmi, smoke], axis=1)[:, :q]
    cov_names = ["age", "sex", "bmi", "smoking"][:q]

    # Standardize covariates
    C = (C_raw - C_raw.mean(axis=0)) / (C_raw.std(axis=0) + 1e-12)

    # ---- Exposures: block-correlated MVN on log scale → exp → lognormal ----
    Sigma = _block_cov(p, cfg.block_sizes, cfg.rho_within, cfg.rho_between)
    L = np.linalg.cholesky(Sigma)
    Z = rng.normal(size=(n, p)) @ L.T  # ~ N(0, Sigma)

    # Inject realistic confounder-exposure relationship (age/smoking affect exposures)
    conf_effect = rng.normal(scale=0.25, size=(q, p))
    Z = Z + C @ conf_effect

    # Lognormal marginals with per-exposure scale
    scales = rng.uniform(0.4, 1.2, size=p)
    means = rng.uniform(-1.0, 2.0, size=p)
    X_raw = np.exp(Z * scales + means)  # positive, right-skewed

    # ---- Left-censoring at LOD ----
    X_lod = X_raw.copy()
    if cfg.lod_frac > 0:
        lod_vals = np.quantile(X_raw, cfg.lod_frac, axis=0)
        below = X_raw < lod_vals
        # Replace with LOD/sqrt(2)
        X_lod = np.where(below, lod_vals / np.sqrt(2.0), X_raw)

    # Modeling feature matrix: log-transformed (standardization deferred until
    # after the train/test split so test rows do not contribute to the mean/std
    # used by training models).
    X_log = np.log(X_lod + 1e-6)
    # Provisional all-data standardized X is only used to drive the response
    # generator (so coefficients stay on a comparable scale across seeds).
    X_full = (X_log - X_log.mean(axis=0)) / (X_log.std(axis=0) + 1e-12)

    # Quantile transform (another common preprocessing) — also computed on
    # the full pre-split matrix; train/test slices below.
    X_quantile_full = np.empty_like(X_full)
    for j in range(p):
        ranks = X_full[:, j].argsort().argsort()
        X_quantile_full[:, j] = (ranks + 0.5) / n  # uniform quantiles
    # Map to standard normal quantiles
    from scipy.special import ndtri  # inverse CDF of N(0,1)

    X_quantile_full = ndtri(np.clip(X_quantile_full, 1e-5, 1 - 1e-5))

    # ---- Generate response ----
    # Select active exposures: bias toward first index of each block (representative)
    block_starts: list[int] = []
    idx = 0
    for bs in cfg.block_sizes:
        if idx >= p:
            break
        block_starts.append(idx)
        idx += bs
    # Ensure we pick from different blocks first
    active_idx = list(rng.choice(block_starts, size=min(len(block_starts), cfg.n_active), replace=False))
    remaining = cfg.n_active - len(active_idx)
    if remaining > 0:
        pool = [j for j in range(p) if j not in active_idx]
        extra = list(rng.choice(pool, size=remaining, replace=False))
        active_idx.extend(extra)
    active_idx = sorted(int(i) for i in active_idx)

    beta_linear = np.zeros(p)
    beta_quad = np.zeros(p)

    if cfg.has_linear:
        coefs = rng.uniform(0.25, 0.75, size=cfg.n_active)
        if cfg.counteracting:
            signs = np.ones(cfg.n_active)
            signs[::2] = -1.0
            rng.shuffle(signs)
            coefs = coefs * signs
        for i, j in enumerate(active_idx):
            beta_linear[j] = coefs[i]

    if cfg.has_nonlinear:
        quads = rng.uniform(0.15, 0.35, size=cfg.n_active)
        for i, j in enumerate(active_idx):
            beta_quad[j] = quads[i]

    interaction_pairs: list[tuple[int, int]] = []
    interaction_thetas: list[float] = []
    if cfg.has_interactions and len(active_idx) >= 2:
        pairs_all = [(i, j) for i in active_idx for j in active_idx if i < j]
        n_pairs = min(3, len(pairs_all))
        if n_pairs > 0:
            sel = rng.choice(len(pairs_all), size=n_pairs, replace=False)
            interaction_pairs = [pairs_all[int(k)] for k in sel]
            interaction_thetas = list(rng.uniform(0.2, 0.5, size=n_pairs))

    gamma_cov = rng.uniform(-0.6, 0.6, size=q)

    def _h(xx: np.ndarray) -> np.ndarray:
        h = xx @ beta_linear
        if np.any(beta_quad != 0):
            h = h + (xx**2 - 1.0) @ beta_quad
        for (i, j), t in zip(interaction_pairs, interaction_thetas):
            h = h + t * xx[:, i] * xx[:, j]
        return h

    h_all = _h(X_full)
    eps = rng.normal(scale=cfg.noise_sd, size=n)
    y_cont = h_all + C @ gamma_cov + eps

    if cfg.task == "classification":
        prob = 1.0 / (1.0 + np.exp(-(y_cont - y_cont.mean())))
        y = (rng.uniform(size=n) < prob).astype(float)
    else:
        y = y_cont

    # Train/test split
    perm = rng.permutation(n)
    n_tr = int(round(cfg.train_frac * n))
    tr_idx, te_idx = perm[:n_tr], perm[n_tr:]

    # Train-only standardization for the modeling X. The pre-split standardized
    # X_full was only used to keep the response generator on a stable scale —
    # downstream models receive a leakage-free X so test means/stds never
    # influenced training-side normalization.
    mu_tr = X_log[tr_idx].mean(axis=0)
    sd_tr = X_log[tr_idx].std(axis=0)
    sd_tr = np.where(sd_tr < 1e-12, 1.0, sd_tr)
    X_tr_std = (X_log[tr_idx] - mu_tr) / sd_tr
    X_te_std = (X_log[te_idx] - mu_tr) / sd_tr

    # X_quantile_full uses ranks across all rows; for downstream code that
    # consumes the pre-split slice we keep the same convention.
    X_quantile_tr = X_quantile_full[tr_idx]
    X_quantile_te = X_quantile_full[te_idx]

    # True psi = E[h(X+1) - h(X)] for overall-effect benchmark, evaluated on
    # the test partition's response-generator-scale X (X_full).
    true_psi = float(np.mean(_h(X_full[te_idx] + 1.0) - _h(X_full[te_idx])))

    names = [f"Exp{j+1:02d}" for j in range(p)]

    return {
        "train": {"X": X_tr_std, "C": C[tr_idx], "y": y[tr_idx], "X_raw": X_raw[tr_idx], "X_quantile": X_quantile_tr},
        "test": {"X": X_te_std, "C": C[te_idx], "y": y[te_idx], "X_raw": X_raw[te_idx], "X_quantile": X_quantile_te},
        "all": {"X": X_full, "C": C, "y": y, "X_raw": X_raw, "X_quantile": X_quantile_full},
        "truth": {
            "active_idx": active_idx,
            "beta_linear": beta_linear.tolist(),
            "beta_quadratic": beta_quad.tolist(),
            "interaction_pairs": interaction_pairs,
            "interaction_thetas": interaction_thetas,
            "gamma_cov": gamma_cov.tolist(),
            "true_psi_delta1": true_psi,
        },
        "names": names,
        "cov_names": cov_names,
        "task": cfg.task,
        "config": cfg.__dict__,
    }
