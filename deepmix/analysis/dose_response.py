"""
Dose-response curve functions, analogous to BKMR univariate/bivariate h-functions.
"""

from __future__ import annotations

import numpy as np
import torch

from ..model.deepmix import DeepMix


def dose_response_single(
    model: DeepMix,
    X: np.ndarray,
    exposure_idx: int,
    C: np.ndarray | None = None,
    grid_points: int = 50,
    n_mc_dropout: int = 0,
    device: str | torch.device = "cpu",
) -> dict[str, np.ndarray]:
    """
    Single-exposure dose-response curve.

    Fix all other exposures at their median, vary exposure_idx across its
    observed range. Record predicted Y at each grid point.

    Analogous to BKMR univariate h-function.

    Parameters
    ----------
    model        : trained DeepMix
    X            : (n, p) observed exposure data
    exposure_idx : index of the exposure to vary
    C            : (n, q) covariates — if provided, use column medians as reference
    grid_points  : number of grid values
    n_mc_dropout : number of MC-dropout samples for CI (0 = deterministic)
    device       : torch device

    Returns
    -------
    dict:
      exposure_values : (grid_points,)
      y_pred          : (grid_points,)
      ci_lower        : (grid_points,) or None
      ci_upper        : (grid_points,) or None
    """
    device = torch.device(device)
    model.eval()
    model.to(device)

    n, p = X.shape
    X_ref = np.median(X, axis=0)  # (p,) reference point — all at median

    # Grid for the target exposure
    x_min = float(X[:, exposure_idx].min())
    x_max = float(X[:, exposure_idx].max())
    grid = np.linspace(x_min, x_max, grid_points)

    # Build input matrix: (grid_points, p)
    X_grid = np.tile(X_ref, (grid_points, 1)).copy()
    X_grid[:, exposure_idx] = grid

    # Covariate reference (median)
    C_ref: torch.Tensor | None = None
    if C is not None:
        C_med = np.median(C, axis=0, keepdims=True)
        C_ref = torch.tensor(
            np.tile(C_med, (grid_points, 1)), dtype=torch.float32, device=device
        )

    X_t = torch.tensor(X_grid, dtype=torch.float32, device=device)

    if n_mc_dropout > 0:
        # Enable dropout at inference for uncertainty
        model.train()  # keeps dropout active
        preds = []
        with torch.no_grad():
            for _ in range(n_mc_dropout):
                y_hat, _, _ = model(X_t, C_ref)
                preds.append(y_hat.cpu().numpy().reshape(-1))
        model.eval()
        preds_arr = np.stack(preds, axis=0)  # (mc, grid)
        y_pred = preds_arr.mean(axis=0)
        ci_lower = np.percentile(preds_arr, 2.5, axis=0)
        ci_upper = np.percentile(preds_arr, 97.5, axis=0)
    else:
        with torch.no_grad():
            y_hat, _, _ = model(X_t, C_ref)
        y_pred = y_hat.cpu().numpy().reshape(-1)
        ci_lower = None
        ci_upper = None

    return {
        "exposure_values": grid,
        "y_pred": y_pred,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "exposure_idx": exposure_idx,
    }


def interaction_surface(
    model: DeepMix,
    X: np.ndarray,
    exp_i: int,
    exp_j: int,
    C: np.ndarray | None = None,
    grid_size: int = 30,
    device: str | torch.device = "cpu",
) -> dict[str, np.ndarray]:
    """
    Bivariate interaction surface.

    Create 2D grid varying exposures i and j, fix all others at median.
    Predict Y at each grid point.

    Analogous to BKMR bivariate h-function.

    Parameters
    ----------
    model     : trained DeepMix
    X         : (n, p)
    exp_i     : first exposure index
    exp_j     : second exposure index
    C         : (n, q) covariates, optional
    grid_size : size of each grid dimension (total = grid_size^2 evaluations)
    device    : torch device

    Returns
    -------
    dict:
      grid_i     : (grid_size,) values for exposure i
      grid_j     : (grid_size,) values for exposure j
      y_matrix   : (grid_size, grid_size) predicted Y surface
    """
    device = torch.device(device)
    model.eval()
    model.to(device)

    _, p = X.shape
    X_ref = np.median(X, axis=0)

    gi = np.linspace(X[:, exp_i].min(), X[:, exp_i].max(), grid_size)
    gj = np.linspace(X[:, exp_j].min(), X[:, exp_j].max(), grid_size)
    grid_I, grid_J = np.meshgrid(gi, gj, indexing="ij")  # (grid_size, grid_size)

    n_pts = grid_size * grid_size
    X_grid = np.tile(X_ref, (n_pts, 1)).copy()
    X_grid[:, exp_i] = grid_I.reshape(-1)
    X_grid[:, exp_j] = grid_J.reshape(-1)

    C_ref: torch.Tensor | None = None
    if C is not None:
        C_med = np.median(C, axis=0, keepdims=True)
        C_ref = torch.tensor(
            np.tile(C_med, (n_pts, 1)), dtype=torch.float32, device=device
        )

    X_t = torch.tensor(X_grid, dtype=torch.float32, device=device)

    with torch.no_grad():
        y_hat, _, _ = model(X_t, C_ref)

    y_matrix = y_hat.cpu().numpy().reshape(grid_size, grid_size)

    return {
        "grid_i": gi,
        "grid_j": gj,
        "y_matrix": y_matrix,
        "exp_i": exp_i,
        "exp_j": exp_j,
    }
