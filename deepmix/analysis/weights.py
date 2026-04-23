"""
Mixture weight extraction, analogous to WQS weights / BKMR PIP.

Outputs:
  - Raw gate values g_j for each exposure j
  - Normalized weights w_j = g_j / sum(g_j)
  - Binary selection mask at threshold 0.5
  - Bootstrap confidence intervals (optional)
"""

from __future__ import annotations

import copy

import numpy as np

from ..model.deepmix import DeepMix
from ..training.trainer import DeepMixTrainer


def get_mixture_weights(
    model: DeepMix,
    exposure_names: list[str] | None = None,
    threshold: float = 0.5,
    X: np.ndarray | None = None,
    C: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """
    Extract normalized gate values as mixture weights.

    Parameters
    ----------
    model : trained DeepMix
    exposure_names : list of str, optional
    threshold : float
        Gate threshold for binary selection (default 0.5).
    X : (n, p) array, optional
        If provided, also computes gradient-based importance.
    C : (n, q) array, optional
        Covariates for gradient importance.

    Returns
    -------
    dict with keys:
      gates       : (p,) raw gate values
      weights     : (p,) normalized weights (sum to 1)
      selected    : (p,) binary mask
      names       : list[str]
      grad_importance : (p,) gradient-based importance (if X provided)
    """
    model.eval()
    gates = model.get_gates().cpu().numpy()
    gate_sum = gates.sum()
    weights = gates / max(gate_sum, 1e-12)
    selected = (gates >= threshold).astype(float)

    p = model.p
    names = exposure_names if exposure_names is not None else [f"X{i+1}" for i in range(p)]

    result = {
        "gates": gates,
        "weights": weights,
        "selected": selected,
        "names": names,
        "n_selected": int(selected.sum()),
    }

    # Optional gradient-based importance
    if X is not None and hasattr(model, "grad_importance"):
        result["grad_importance"] = model.grad_importance(X, C)

    return result


def bootstrap_mixture_weights(
    X: np.ndarray,
    Y: np.ndarray,
    model_template: DeepMix,
    trainer_kwargs: dict,
    n_bootstrap: int = 100,
    C: np.ndarray | None = None,
    exposure_names: list[str] | None = None,
    threshold: float = 0.5,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """
    Bootstrap confidence intervals for mixture weights.

    Re-fits the model on n_bootstrap bootstrap resamples and collects
    gate value distributions.

    Parameters
    ----------
    X : (n, p)
    Y : (n,)
    model_template : DeepMix instance (used for architecture; weights reset each time)
    trainer_kwargs : dict for DeepMixTrainer
    n_bootstrap : int
    C : (n, q) or None
    exposure_names : list[str] or None
    threshold : float
        Gate threshold for binary selection (default 0.5).
    seed : int

    Returns
    -------
    dict:
      gates_mean    : (p,)
      gates_std     : (p,)
      ci_lower      : (p,) 2.5th percentile
      ci_upper      : (p,) 97.5th percentile
      weights_mean  : (p,)
      selected_freq : (p,) fraction of bootstraps where gate >= threshold
      names         : list[str]
    """
    rng = np.random.default_rng(seed)
    n, p = X.shape
    all_gates = np.zeros((n_bootstrap, p))

    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        X_b = X[idx]
        Y_b = Y[idx]
        C_b = C[idx] if C is not None else None

        # Fresh model with same architecture
        m = copy.deepcopy(model_template)
        # Re-initialize weights
        for module in m.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()

        trainer = DeepMixTrainer(m, verbose=False, **trainer_kwargs)
        trainer.fit(X_b, Y_b, C_b)
        all_gates[b] = m.get_gates().cpu().numpy()

    names = exposure_names if exposure_names is not None else [f"X{i+1}" for i in range(p)]
    gates_mean = all_gates.mean(axis=0)
    gate_sum = gates_mean.sum()

    return {
        "gates_mean": gates_mean,
        "gates_std": all_gates.std(axis=0),
        "ci_lower": np.percentile(all_gates, 2.5, axis=0),
        "ci_upper": np.percentile(all_gates, 97.5, axis=0),
        "weights_mean": gates_mean / max(gate_sum, 1e-12),
        "selected_freq": (all_gates >= threshold).mean(axis=0),
        "names": names,
        "all_gates": all_gates,
    }
