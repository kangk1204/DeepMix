"""
Composite loss for DeepMix:

  L_total = alpha * L_prediction + beta * L_reconstruction
          + lambda_ * L_sparsity + gamma * L_bimodal
          + mono_weight * L_monotonicity   [optional; T2.1 toxicology prior]

  L_prediction     = MSE(Y, Ŷ)        or  BCE(Y, Ŷ)    [per sample, mean]
  L_reconstruction = (1/p) * MSE(X, X̂)               [per sample, mean over features]
  L_sparsity       = gate_module.regularization()      [sum of P(gate_j > 0)]
  L_bimodal        = sum of g_j*(1-g_j)               [0 when all gates are 0 or 1]
  L_monotonicity   = Σ_j g_j * ReLU(-direction_j * ∂Ŷ/∂x_j)²  [gate-weighted]
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model.deepmix import DeepMix


class DeepMixLoss(nn.Module):
    """
    Composite loss with dynamically adjustable weights.

    Parameters
    ----------
    alpha : float
        Prediction loss weight.
    beta : float
        Reconstruction loss weight.
    lambda_ : float
        Sparsity penalty weight (updated by SparsityScheduler).
    gamma : float
        Bimodality penalty weight (encourages gates toward 0 or 1).
    task : str
        "regression" (MSE) or "classification" (BCE).
    mono_weight : float
        Monotonicity-penalty weight (default 0.0 = off). Requires
        ``monotonicity_direction`` to be non-None and any direction entry to
        be non-zero.
    monotonicity_direction : Tensor | None
        Shape ``(p,)`` with entries in ``{-1, 0, +1}``. ``+1`` = predicted
        outcome should be monotonically increasing in feature j; ``-1`` =
        decreasing; ``0`` = no constraint (the common "no-prior" case).
        Typical toxicology prior: all active contaminants get ``+1`` (more
        exposure → more adverse outcome).
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.5,
        lambda_: float = 0.0,
        gamma: float = 0.0,
        task: str = "regression",
        mono_weight: float = 0.0,
        monotonicity_direction: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.lambda_ = float(lambda_)
        self.gamma = float(gamma)
        self.task = task
        self.mono_weight = float(mono_weight)
        # Register as buffer so it moves with .to(device).
        if monotonicity_direction is not None:
            dir_t = torch.as_tensor(monotonicity_direction, dtype=torch.float32)
            self.register_buffer("mono_dir", dir_t, persistent=False)
        else:
            self.mono_dir = None

    def forward(
        self,
        model: DeepMix,
        Y_hat: torch.Tensor,
        X_hat: torch.Tensor,
        Y: torch.Tensor,
        X: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
        C: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Compute composite loss.

        Parameters
        ----------
        model          : DeepMix instance (for gate regularization)
        Y_hat          : Tensor (batch, 1)
        X_hat          : Tensor (batch, p)
        Y              : Tensor (batch,) or (batch, 1)
        X              : Tensor (batch, p)   — original (un-gated) exposures
        sample_weights : Tensor (batch,) optional — NHANES survey weights
        C              : Tensor (batch, q) or None — covariates for
                         monotonicity-penalty forward passes (required when
                         ``mono_weight > 0`` and the model was fit with C)

        Returns
        -------
        dict with keys: total, prediction, reconstruction, sparsity, bimodal, monotonicity
        """
        Y_flat = Y.reshape(-1)
        Y_hat_flat = Y_hat.reshape(-1)

        # --- Prediction loss ---
        if self.task == "regression":
            pred_loss_per_sample = F.mse_loss(Y_hat_flat, Y_flat, reduction="none")
        else:
            pred_loss_per_sample = F.binary_cross_entropy(
                Y_hat_flat, Y_flat.float(), reduction="none"
            )

        if sample_weights is not None:
            w = sample_weights / sample_weights.sum()
            pred_loss = (pred_loss_per_sample * w).sum()
        else:
            pred_loss = pred_loss_per_sample.mean()

        # --- Reconstruction loss: (1/p) * MSE(X, X_hat) ---
        recon_loss = F.mse_loss(X_hat, X, reduction="mean")  # already averages over p

        # --- Sparsity penalty ---
        sparsity_loss = model.gate_regularization()

        # --- Bimodality penalty ---
        bimodal_loss = model.gate_bimodal_penalty()

        # --- Monotonicity prior (optional, T2.1 toxicology layer) ---
        # For each feature j with a non-zero direction prior d_j, we want
        # d_j · ∂Ŷ/∂x_j ≥ 0 on average. Violations are penalized squared,
        # weighted by the current gate value so closed gates contribute
        # nothing (they do not affect prediction anyway).
        mono_loss = torch.tensor(0.0, device=Y_hat.device, dtype=Y_hat.dtype)
        if (
            self.mono_weight > 0.0
            and self.mono_dir is not None
            and torch.any(self.mono_dir != 0)
        ):
            # Compute ∂Ŷ/∂X via one extra autograd pass. Re-run forward with
            # gradient tracking; we need create_graph=True so the penalty
            # contributes gradients to the backbone parameters.
            X_grad = X.detach().clone().requires_grad_(True)
            Y_hat_grad, _, _ = model(X_grad, C)
            grads = torch.autograd.grad(
                Y_hat_grad.sum(), X_grad,
                create_graph=True, retain_graph=True, allow_unused=False,
            )[0]  # (batch, p)
            dir_vec = self.mono_dir.to(grads.device, grads.dtype)
            # violation > 0 where direction is encoded wrongly.
            violation = F.relu(-dir_vec.unsqueeze(0) * grads)  # (batch, p)
            # Gate-weight so closed features don't contribute.
            gate = model.gate.get_gates().to(grads.device, grads.dtype).detach()
            per_feat = (violation ** 2).mean(dim=0) * gate  # (p,)
            mono_loss = per_feat.sum()

        total = (
            self.alpha * pred_loss
            + self.beta * recon_loss
            + self.lambda_ * sparsity_loss
            + self.gamma * bimodal_loss
            + self.mono_weight * mono_loss
        )

        return {
            "total": total,
            "prediction": pred_loss.detach(),
            "reconstruction": recon_loss.detach(),
            "sparsity": sparsity_loss.detach(),
            "bimodal": bimodal_loss.detach(),
            "monotonicity": mono_loss.detach(),
        }
