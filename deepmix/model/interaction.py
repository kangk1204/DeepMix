"""
InteractionNetwork: Shared MLP backbone with residual connections.

Learns nonlinear interactions among gated exposures and covariates.

Architecture:
  input = concat(X_gated, C)   shape: (batch, p + q)
  → Linear(p+q, 128) + BatchNorm + GELU + Dropout
  → residual block: Linear(128, 128) + BN + GELU + Dropout
  → Linear(128, 64) + BN + GELU + Dropout
  → residual block: Linear(64, 64) + BN + GELU + Dropout
  → Linear(64, 32) + BN + GELU
  output: h  shape: (batch, 32)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _ResidualBlock(nn.Module):
    """Single residual block: Linear → BN → GELU → Dropout → Linear → BN + skip."""

    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class InteractionNetwork(nn.Module):
    """
    Shared representation network.

    Parameters
    ----------
    p : int
        Number of exposures (after gating).
    q : int
        Number of covariates (0 if no covariates).
    hidden_dims : list[int]
        Sizes of hidden layers (default [128, 64, 32]).
    dropout : float
        Dropout rate between layers (default 0.3).
    """

    def __init__(
        self,
        p: int,
        q: int = 0,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64, 32]
        if len(hidden_dims) < 1:
            raise ValueError("hidden_dims must have at least one element")

        self.p = int(p)
        self.q = int(q)
        self.out_dim = hidden_dims[-1]

        in_dim = self.p + self.q
        layers: list[nn.Module] = []

        prev_dim = in_dim
        for i, h_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.GELU())
            if i < len(hidden_dims) - 1:
                layers.append(nn.Dropout(dropout))
            # Add residual block when dimension stays the same
            if prev_dim == h_dim:
                layers.append(_ResidualBlock(h_dim, dropout))
            prev_dim = h_dim

        self.net = nn.Sequential(*layers)

    def forward(self, X_gated: torch.Tensor, C: torch.Tensor | None = None) -> torch.Tensor:
        """
        Parameters
        ----------
        X_gated : Tensor (batch, p)
        C       : Tensor (batch, q) or None — if None and q>0, zeros are used

        Returns
        -------
        h : Tensor (batch, out_dim)
        """
        if self.q > 0:
            if C is not None and C.shape[1] > 0:
                inp = torch.cat([X_gated, C], dim=1)
            else:
                # Pad with zeros when covariates are missing
                zeros = torch.zeros(X_gated.shape[0], self.q,
                                    dtype=X_gated.dtype, device=X_gated.device)
                inp = torch.cat([X_gated, zeros], dim=1)
        else:
            inp = X_gated
        return self.net(inp)

    def extra_repr(self) -> str:
        return f"p={self.p}, q={self.q}, out_dim={self.out_dim}"
