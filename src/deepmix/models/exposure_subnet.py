from __future__ import annotations

try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError as e:  # pragma: no cover
    raise ModuleNotFoundError(
        "deepmix.models requires PyTorch. Create a venv and `pip install torch`."
    ) from e


class ExposureSubnet(nn.Module):
    """
    2-layer MLP for a single exposure: phi_i(x_i).
    """

    def __init__(self, hidden_dim: int = 32, dropout: float = 0.0):
        super().__init__()
        p = float(dropout)
        if p < 0.0 or p >= 1.0:
            raise ValueError("dropout must be in [0, 1)")
        d1 = nn.Dropout(p) if p > 0.0 else nn.Identity()
        d2 = nn.Dropout(p) if p > 0.0 else nn.Identity()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            d1,
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            d2,
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_i: torch.Tensor) -> torch.Tensor:  # (batch, 1) -> (batch, 1)
        return self.net(x_i)
