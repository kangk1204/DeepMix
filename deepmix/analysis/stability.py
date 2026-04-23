"""
Stability selection for DeepMix gates.

Following Meinshausen & Bühlmann (2010), re-fit the model on B random
subsamples and record how often each feature's gate is active.  The
``selection_probability`` (fraction of resamples where gate >= threshold)
is more reliable than a single fit and can be used both as an importance
score and as a filtering criterion.
"""

from __future__ import annotations


import numpy as np

from ..training.trainer import DeepMixTrainer


def stability_selection(
    model_factory,
    X: np.ndarray,
    Y: np.ndarray,
    C: np.ndarray | None = None,
    sample_weights: np.ndarray | None = None,
    *,
    n_resamples: int = 50,
    subsample_frac: float = 0.5,
    seed: int = 0,
    trainer_kwargs: dict | None = None,
    threshold: float = 0.5,
    verbose: bool = False,
) -> dict[str, np.ndarray]:
    """
    Estimate stability-selection probabilities for DeepMix gates.

    Parameters
    ----------
    model_factory : callable() -> DeepMix
        Zero-argument factory returning a fresh untrained model.
    X, Y, C, sample_weights : training arrays
    n_resamples : int
        Number of bootstrap resamples.
    subsample_frac : float
        Fraction of rows used in each resample.
    seed : int
    trainer_kwargs : dict
    threshold : float
        Gate threshold for binary "selected".
    verbose : bool

    Returns
    -------
    dict with:
        gates_all           (n_resamples, p) gate values
        selection_prob      (p,) fraction of resamples where gate >= threshold
        mean_gate           (p,) mean gate value
        ci_lower / upper    (p,) 2.5 / 97.5 percentile of gate distribution
    """
    from ..utils.reproducibility import seed_everything

    if trainer_kwargs is None:
        trainer_kwargs = {}
    rng = np.random.default_rng(seed)
    n = len(Y)
    m = max(1, int(round(subsample_frac * n)))

    # Determine p by instantiating the factory once
    probe = model_factory()
    p = probe.p
    del probe

    gates_all = np.zeros((n_resamples, p))

    for b in range(n_resamples):
        idx = rng.choice(n, size=m, replace=False)
        Xb = X[idx]
        Yb = Y[idx]
        Cb = C[idx] if C is not None else None
        Wb = sample_weights[idx] if sample_weights is not None else None

        seed_everything(seed * 10_000 + b)
        model = model_factory()
        tk = dict(trainer_kwargs)
        tk.setdefault("verbose", False)
        tk["seed"] = seed * 10_000 + b
        tr = DeepMixTrainer(model, **tk)
        tr.fit(Xb, Yb, Cb, Wb)
        gates_all[b] = model.get_gates().detach().cpu().numpy().reshape(-1)
        if verbose:
            print(f"  [stab {b+1}/{n_resamples}] n_selected={int((gates_all[b]>=threshold).sum())}")

    selection_prob = (gates_all >= threshold).mean(axis=0)
    mean_gate = gates_all.mean(axis=0)
    ci_lower = np.percentile(gates_all, 2.5, axis=0)
    ci_upper = np.percentile(gates_all, 97.5, axis=0)

    return {
        "gates_all": gates_all,
        "selection_prob": selection_prob,
        "mean_gate": mean_gate,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
    }
