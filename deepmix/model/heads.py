"""
Dual-head output modules.

Head A — PredictionHead:
  h → Linear(32, 16) → GELU → Linear(16, 1)
  Output: Ŷ (continuous or binary)

Head B — ReconstructionHead:
  h → Linear(32, 64) → GELU → Linear(64, p)
  Output: X̂ (reconstructs full exposure vector)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PredictionHead(nn.Module):
    """
    Head A: Predicts health outcome Y from shared representation.

    Parameters
    ----------
    in_dim : int
        Dimension of shared representation h (default 32).
    task : str
        "regression" (no output activation) or "classification" (sigmoid).
    """

    def __init__(self, in_dim: int = 32, task: str = "regression") -> None:
        super().__init__()
        if task not in ("regression", "classification"):
            raise ValueError(f"task must be 'regression' or 'classification', got {task!r}")
        self.task = task

        self.net = nn.Sequential(
            nn.Linear(in_dim, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        h : Tensor (batch, in_dim)

        Returns
        -------
        Ŷ : Tensor (batch, 1)
        """
        out = self.net(h)
        if self.task == "classification":
            out = torch.sigmoid(out)
        return out


class ReconstructionHead(nn.Module):
    """
    Head B: Reconstructs full exposure matrix X from shared representation.

    Forces the model to select features that represent the full mixture
    pattern, not just those correlated with Y.

    Parameters
    ----------
    in_dim : int
        Dimension of shared representation h (default 32).
    p : int
        Number of exposures to reconstruct.
    mode : str
        "legacy" — flat h (batch, in_dim) → X_hat (batch, p). Default.
        "shared" — per-exposure h_j (batch, d_embed) → x_hat_j (batch, 1),
                   applied to H (batch, p, d_embed) → X_hat (batch, p).
    """

    def __init__(self, in_dim: int = 32, p: int = 10, mode: str = "legacy") -> None:
        super().__init__()
        if p <= 0:
            raise ValueError(f"p must be positive, got {p}")
        if mode not in ("legacy", "shared"):
            raise ValueError(f"mode must be 'legacy' or 'shared', got {mode!r}")
        self.p = int(p)
        self.mode = mode

        if mode == "legacy":
            self.net = nn.Sequential(
                nn.Linear(in_dim, 64),
                nn.GELU(),
                nn.Linear(64, self.p),
            )
        else:
            # Shared decoder: each h_j (d_embed,) → x_hat_j (1,)
            mid = max(in_dim // 2, 4)
            self.decoder = nn.Sequential(
                nn.Linear(in_dim, mid),
                nn.GELU(),
                nn.Linear(mid, 1),
            )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        h : Tensor
            mode="legacy": (batch, in_dim)
            mode="shared": (batch, p, d_embed)

        Returns
        -------
        X_hat : Tensor (batch, p)
        """
        if self.mode == "legacy":
            return self.net(h)
        else:
            # h: (batch, p, d_embed) → apply shared decoder to each position
            # decoder output: (batch, p, 1) → squeeze to (batch, p)
            return self.decoder(h).squeeze(-1)

    def extra_repr(self) -> str:
        return f"p={self.p}, mode={self.mode!r}"
