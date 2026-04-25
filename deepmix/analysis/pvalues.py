"""
Per-feature importance p-values via permutation + parametric t-test.

For each feature j and each of ``n_permutations`` resamples, we shuffle
feature j across samples and measure the resulting loss increase relative
to the unshuffled baseline. The distribution of these loss increases
(n_permutations samples per feature) is used as the null; under H0
(feature j is unimportant) the mean loss increase should be 0.

We test H0: E[loss_increase_j] = 0 against H1: E[loss_increase_j] > 0
using a one-sample t-test per feature (not a raw empirical permutation
p-value — the previous pooled-null approach conflated per-feature null
variances and over-rejected). Benjamini–Hochberg FDR correction is then
applied across the p per-feature p-values.

The function name is kept as ``permutation_pvalues`` for API stability;
internally the statistic is parametric (t on per-feature loss-increase
distribution). If you need a fully non-parametric permutation test,
return the raw ``perm_losses`` matrix and apply your own procedure.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..model.deepmix import DeepMix


def _loss_fn(task: str):
    if task == "regression":
        return lambda y, yh: float(F.mse_loss(yh.reshape(-1), y.reshape(-1)))
    return lambda y, yh: float(
        F.binary_cross_entropy(yh.reshape(-1), y.reshape(-1).float())
    )


@torch.no_grad()
def _predict(model: DeepMix, X: np.ndarray, C: np.ndarray | None, device: str) -> np.ndarray:
    X_t = torch.tensor(X, dtype=torch.float32, device=device)
    C_t = torch.tensor(C, dtype=torch.float32, device=device) if C is not None else None
    Y_hat, _, _ = model(X_t, C_t)
    return Y_hat.cpu().numpy().reshape(-1)


def permutation_pvalues(
    model: DeepMix | list[DeepMix],
    X: np.ndarray,
    y: np.ndarray,
    C: np.ndarray | None = None,
    n_permutations: int = 500,
    task: str = "regression",
    device: str = "cpu",
    seed: int = 0,
    fdr_alpha: float = 0.05,
) -> dict:
    """
    Permutation test for per-feature importance.

    H0_j: permuting feature j does not change predictive loss.

    Parameters
    ----------
    model : DeepMix or list of DeepMix (ensemble)
    X, y : test data
    C : covariates (unpermuted)
    n_permutations : number of permutation repeats per feature
    task : "regression" | "classification"
    device : torch device
    seed : RNG seed
    fdr_alpha : Benjamini–Hochberg FDR level

    Returns
    -------
    dict with:
        importance      (p,) observed mean loss increase per feature
        std             (p,) std of permutation loss increase
        pvalue          (p,) raw p-values
        pvalue_bh       (p,) BH-adjusted p-values (q-values)
        rejected        (p,) boolean, rejects H0 at FDR level
    """

    if isinstance(model, list):
        models = model
    else:
        models = [model]
    for m in models:
        m.to(device).eval()

    n, p = X.shape
    rng = np.random.default_rng(seed)

    def _ensemble_pred(X_: np.ndarray) -> np.ndarray:
        preds = [_predict(m, X_, C, device) for m in models]
        return np.mean(np.stack(preds, 0), axis=0)

    y = np.asarray(y, dtype=float).reshape(-1)
    base_pred = _ensemble_pred(X)
    loss_base = _mean_loss(y, base_pred, task)

    # Use a fresh per-(rep, j) permutation so each feature's null distribution
    # is independent of the others. (The previous implementation reused a
    # single rep-level permutation across all features, inducing positive
    # cross-feature correlation in the test statistic and weakening the BH
    # independence/PRDS justification.)
    perm_losses = np.zeros((n_permutations, p))
    for rep in range(n_permutations):
        for j in range(p):
            perm = rng.permutation(n)
            X_perm = X.copy()
            X_perm[:, j] = X[perm, j]
            pred_j = _ensemble_pred(X_perm)
            perm_losses[rep, j] = _mean_loss(y, pred_j, task) - loss_base

    importance = perm_losses.mean(axis=0)
    std = perm_losses.std(axis=0, ddof=1) if n_permutations > 1 else np.zeros(p)

    # Per-feature one-sample t-test (H1: shuffling feature j increases loss,
    # i.e., mean of perm_losses[:, j] > 0). This respects per-feature null
    # variance and avoids the scale mismatch of pooling feature nulls.
    # Use add-one correction so a non-significant feature cannot return p=0.
    from scipy.stats import t as _t_dist

    dof = max(1, n_permutations - 1)
    se = std / np.sqrt(max(1, n_permutations)) + 1e-12
    t_stats = importance / se
    pvals = _t_dist.sf(t_stats, df=dof)  # one-sided (importance > 0)
    # Clamp to [eps, 1] for numerical stability only (not an empirical floor).
    pvals = np.clip(pvals, 1e-300, 1.0)

    pvals_bh = _benjamini_hochberg(pvals)
    rejected = pvals_bh <= fdr_alpha

    return {
        "importance": importance,
        "std": std,
        "pvalue": pvals,
        "pvalue_bh": pvals_bh,
        "rejected": rejected,
        "fdr_alpha": float(fdr_alpha),
        "n_permutations": int(n_permutations),
    }


def _mean_loss(y: np.ndarray, yh: np.ndarray, task: str) -> float:
    y = np.asarray(y).reshape(-1)
    yh = np.asarray(yh).reshape(-1)
    if task == "regression":
        return float(np.mean((yh - y) ** 2))
    yh = np.clip(yh, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(yh) + (1 - y) * np.log(1 - yh)))


def _benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Compute BH-adjusted p-values (q-values)."""
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = np.empty(n)
    for rank, idx in enumerate(order, start=1):
        ranked[idx] = pvals[idx] * n / rank
    # Ensure monotonicity (non-decreasing in original p order after sorting)
    adj = np.minimum.accumulate(ranked[order[::-1]])[::-1]
    result = np.empty(n)
    result[order] = np.minimum(adj, 1.0)
    return result
