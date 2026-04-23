"""
Overall mixture effect, analogous to BKMR overall mixture effect.

Simultaneously shift all exposures from reference quantile to comparison
quantile and measure change in predicted Y.
"""

from __future__ import annotations

import numpy as np
import torch

from ..model.deepmix import DeepMix


def overall_mixture_effect(
    model: DeepMix,
    X: np.ndarray,
    C: np.ndarray | None = None,
    quantile_range: tuple[float, float] = (0.25, 0.75),
    n_quantile_steps: int = 10,
    n_bootstrap: int = 0,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """
    Estimate overall mixture effect by simultaneously moving all exposures
    from a low to a high quantile.

    Steps:
      1. Set all exposures to reference quantile (q_low) → predict Y_low
      2. Set all exposures to comparison quantile (q_high) → predict Y_high
      3. ΔY = Y_high - Y_low
      4. Repeat across quantile grid for cumulative effect curve

    Parameters
    ----------
    model           : trained DeepMix
    X               : (n, p) observed exposure data
    C               : (n, q) covariates, optional
    quantile_range  : (q_low, q_high) tuple
    n_quantile_steps: number of quantile comparison points along q_high axis
    n_bootstrap     : bootstrap resamples for CI (0 = point estimate only)
    device          : torch device
    seed            : RNG seed for bootstrap

    Returns
    -------
    dict:
      q_high_grid   : (n_quantile_steps,) high quantile values used
      delta_y       : (n_quantile_steps,) mean ΔY at each comparison
      ci_lower      : (n_quantile_steps,) or None
      ci_upper      : (n_quantile_steps,) or None
      q_low         : float  reference quantile
    """
    device = torch.device(device)
    model.eval()
    model.to(device)

    q_low, q_high_max = quantile_range
    q_high_grid = np.linspace(q_low + 0.01, q_high_max, n_quantile_steps)

    C_ref: torch.Tensor | None = None
    if C is not None:
        C_med = torch.tensor(
            np.tile(np.median(C, axis=0, keepdims=True), (1, 1)),
            dtype=torch.float32,
            device=device,
        )
        C_ref = C_med

    def _compute_delta(X_data: np.ndarray) -> np.ndarray:
        deltas = []
        for q_h in q_high_grid:
            X_lo = np.quantile(X_data, q_low, axis=0)
            X_hi = np.quantile(X_data, q_h, axis=0)

            X_lo_t = torch.tensor(X_lo[None, :], dtype=torch.float32, device=device)
            X_hi_t = torch.tensor(X_hi[None, :], dtype=torch.float32, device=device)

            with torch.no_grad():
                y_lo, _, _ = model(X_lo_t, C_ref)
                y_hi, _, _ = model(X_hi_t, C_ref)

            deltas.append(float(y_hi.item() - y_lo.item()))
        return np.array(deltas)

    delta_y = _compute_delta(X)

    ci_lower, ci_upper = None, None
    if n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        n = len(X)
        boot_deltas = np.zeros((n_bootstrap, n_quantile_steps))
        for b in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            boot_deltas[b] = _compute_delta(X[idx])
        ci_lower = np.percentile(boot_deltas, 2.5, axis=0)
        ci_upper = np.percentile(boot_deltas, 97.5, axis=0)

    return {
        "q_high_grid": q_high_grid,
        "delta_y": delta_y,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "q_low": q_low,
    }
