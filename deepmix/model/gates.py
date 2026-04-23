"""
FeatureGateModule: Differentiable feature selection via Hard-Concrete distribution.

Each exposure j has a learnable parameter μ_j (log_alpha).

Training (stochastic):
  u ~ Uniform(0, 1)
  s = sigmoid((log(u) - log(1-u) + μ_j) / temperature)
  z̄ = s * (zeta - gamma) + gamma          # stretch to (gamma, zeta) = (-0.1, 1.1)
  gate_j = clamp(z̄, 0, 1)                # hard-concrete: can be exactly 0 or 1

Inference (deterministic):
  gate_j = clamp(sigmoid(μ_j) * (zeta - gamma) + gamma, 0, 1)

L0 approximation (sparsity penalty):
  P(gate_j > 0) = sigmoid(μ_j - temperature * log(-gamma / zeta))
  L_sparsity = sum_j P(gate_j > 0)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class FeatureGateModule(nn.Module):
    """
    Learnable stochastic gates for differentiable feature selection.

    Parameters
    ----------
    p : int
        Number of exposures (features).
    temperature : float
        Concrete distribution temperature (default 0.1). Lower = more discrete.
    gamma : float
        Lower stretch bound (default -0.1).
    zeta : float
        Upper stretch bound (default 1.1).
    init_mean : float
        Initial mean of μ_j (default 0.0 → gate ≈ 0.5 initially).
    """

    def __init__(
        self,
        p: int,
        temperature: float = 0.1,
        gamma: float = -0.1,
        zeta: float = 1.1,
        init_mean: float = 0.0,
    ) -> None:
        super().__init__()
        if p <= 0:
            raise ValueError(f"p must be positive, got {p}")
        self.p = int(p)
        self.temperature = float(temperature)
        self.gamma = float(gamma)
        self.zeta = float(zeta)

        # Learnable log-alpha parameters, one per exposure
        self.log_alpha = nn.Parameter(torch.full((self.p,), float(init_mean)))

    # ------------------------------------------------------------------
    # Core sampling
    # ------------------------------------------------------------------

    def _sample_gates(self) -> torch.Tensor:
        """Sample gates from Hard-Concrete during training. Returns (p,) tensor."""
        u = torch.zeros_like(self.log_alpha).uniform_().clamp(1e-8, 1 - 1e-8)
        # Binary Concrete reparameterization
        s = torch.sigmoid(
            (torch.log(u) - torch.log(1.0 - u) + self.log_alpha) / self.temperature
        )
        # Stretch to (gamma, zeta)
        z_bar = s * (self.zeta - self.gamma) + self.gamma
        return z_bar.clamp(0.0, 1.0)

    def _deterministic_gates(self) -> torch.Tensor:
        """Deterministic gates for inference. Returns (p,) tensor."""
        z_bar = torch.sigmoid(self.log_alpha) * (self.zeta - self.gamma) + self.gamma
        return z_bar.clamp(0.0, 1.0)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def gate_embeddings(self, H: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply gates to per-exposure embeddings.

        Parameters
        ----------
        H : Tensor (batch, p, d_embed)

        Returns
        -------
        H_gated : Tensor (batch, p, d_embed) — element-wise gated embeddings
        gates   : Tensor (p,) — gate values in [0, 1]
        """
        if H.ndim != 3 or H.shape[1] != self.p:
            raise ValueError(f"Expected H of shape (batch, {self.p}, d_embed), got {tuple(H.shape)}")

        if self.training:
            gates = self._sample_gates()
        else:
            gates = self._deterministic_gates()

        # broadcast (1, p, 1) over (batch, p, d_embed)
        H_gated = H * gates.unsqueeze(0).unsqueeze(-1)
        return H_gated, gates

    def forward(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply gates to input exposures.

        Parameters
        ----------
        X : Tensor of shape (batch, p)

        Returns
        -------
        X_gated : Tensor of shape (batch, p)   — element-wise gated exposures
        gates   : Tensor of shape (p,)          — gate values in [0, 1]
        """
        if X.ndim != 2 or X.shape[1] != self.p:
            raise ValueError(f"Expected X of shape (batch, {self.p}), got {tuple(X.shape)}")

        if self.training:
            gates = self._sample_gates()
        else:
            gates = self._deterministic_gates()

        X_gated = X * gates.unsqueeze(0)  # broadcast over batch
        return X_gated, gates

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def get_gates(self) -> torch.Tensor:
        """Return current deterministic gate values (p,). No grad."""
        with torch.no_grad():
            return self._deterministic_gates()

    def regularization(self) -> torch.Tensor:
        """
        L0-norm approximation: sum of P(gate_j > 0).

        P(z > 0) = sigmoid(μ_j - temperature * log(-gamma / zeta))
        """
        log_ratio = math.log(-self.gamma / self.zeta)
        return torch.sigmoid(self.log_alpha - self.temperature * log_ratio).sum()

    def bimodal_penalty(self) -> torch.Tensor:
        """
        Bimodality penalty: sum of g_j * (1 - g_j) on deterministic gates.

        Equal to 0 when all gates are exactly 0 or 1.
        Maximized (0.25 * p) when all gates are 0.5.
        Encourages gates to polarize toward binary values.
        """
        gates = self._deterministic_gates()
        return (gates * (1.0 - gates)).sum()

    def freeze_inactive_gates(self, threshold: float = 0.5) -> int:
        """
        Permanently close gates below threshold by setting log_alpha to -1000.

        Called at Phase 2 → Phase 3 transition. Once frozen, these gates
        produce deterministic 0 and stop receiving gradient updates.

        Returns number of gates frozen.
        """
        with torch.no_grad():
            gates = self._deterministic_gates()
            inactive = gates < threshold
            n_frozen = int(inactive.sum().item())
            if n_frozen > 0:
                self.log_alpha.data[inactive] = -1000.0
            return n_frozen

    def get_selected_features(self, threshold: float = 0.5) -> torch.Tensor:
        """Binary mask of selected features at given threshold. Shape: (p,)."""
        return (self.get_gates() >= threshold).float()

    def n_selected(self, threshold: float = 0.5) -> int:
        """Number of features with gate >= threshold."""
        return int(self.get_selected_features(threshold).sum().item())

    def extra_repr(self) -> str:
        return (
            f"p={self.p}, temperature={self.temperature}, "
            f"gamma={self.gamma}, zeta={self.zeta}"
        )
