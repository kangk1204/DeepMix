"""
Permutation importance: validate that gate-derived weights agree with
model-agnostic permutation importance.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..model.deepmix import DeepMix


def permutation_importance(
    model: DeepMix,
    X: np.ndarray,
    Y: np.ndarray,
    C: np.ndarray | None = None,
    n_repeats: int = 100,
    task: str = "regression",
    device: str | torch.device = "cpu",
    seed: int = 0,
    exposure_names: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """
    Permutation-based feature importance.

    For each exposure j:
      1. Permute column j in the test set
      2. Measure increase in prediction loss
      3. Compare with gate-based importance

    Parameters
    ----------
    model    : trained DeepMix
    X        : (n, p) test set exposures
    Y        : (n,) test set outcomes
    C        : (n, q) test set covariates, optional
    n_repeats: number of permutation repeats per feature
    task     : "regression" or "classification"
    device   : torch device
    seed     : RNG seed
    exposure_names : list[str] or None

    Returns
    -------
    dict:
      perm_importance  : (p,) mean loss increase from permuting each feature
      perm_std         : (p,) std of loss increase across repeats
      gate_importance  : (p,) gate-based importance (normalized gates)
      spearman_rho     : float  Spearman correlation between perm and gate ranks
      names            : list[str]
    """
    from scipy.stats import spearmanr

    device = torch.device(device)
    model.eval()
    model.to(device)
    rng = np.random.default_rng(seed)

    n, p = X.shape
    names = exposure_names if exposure_names is not None else [f"X{i+1}" for i in range(p)]

    X_t = torch.tensor(X, dtype=torch.float32, device=device)
    Y_t = torch.tensor(Y, dtype=torch.float32, device=device)
    C_t = torch.tensor(C, dtype=torch.float32, device=device) if C is not None else None

    # Baseline loss
    with torch.no_grad():
        Y_hat_base, _, _ = model(X_t, C_t)
        if task == "regression":
            base_loss = float(F.mse_loss(Y_hat_base.reshape(-1), Y_t.reshape(-1)))
        else:
            base_loss = float(
                F.binary_cross_entropy(Y_hat_base.reshape(-1), Y_t.reshape(-1).float())
            )

    perm_losses = np.zeros((n_repeats, p))

    for rep in range(n_repeats):
        for j in range(p):
            X_perm = X.copy()
            perm_idx = rng.permutation(n)
            X_perm[:, j] = X[perm_idx, j]

            X_perm_t = torch.tensor(X_perm, dtype=torch.float32, device=device)
            with torch.no_grad():
                Y_hat_perm, _, _ = model(X_perm_t, C_t)
                if task == "regression":
                    loss_j = float(F.mse_loss(Y_hat_perm.reshape(-1), Y_t.reshape(-1)))
                else:
                    loss_j = float(
                        F.binary_cross_entropy(Y_hat_perm.reshape(-1), Y_t.reshape(-1).float())
                    )
            perm_losses[rep, j] = loss_j - base_loss

    perm_importance = perm_losses.mean(axis=0)
    perm_std = perm_losses.std(axis=0)

    # Gate importance
    gates = model.get_gates().cpu().numpy()
    gate_sum = gates.sum()
    gate_importance = gates / max(gate_sum, 1e-12)

    rho, pval = spearmanr(perm_importance, gate_importance)

    return {
        "perm_importance": perm_importance,
        "perm_std": perm_std,
        "gate_importance": gate_importance,
        "base_loss": base_loss,
        "spearman_rho": float(rho),
        "spearman_pval": float(pval),
        "names": names,
    }
