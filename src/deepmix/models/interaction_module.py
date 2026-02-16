from __future__ import annotations

import math

try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError as e:  # pragma: no cover
    raise ModuleNotFoundError(
        "deepmix.models requires PyTorch. Create a venv and `pip install torch`."
    ) from e


class InteractionModule(nn.Module):
    """
    Pairwise interaction module with self-attention weights.

    Given exposures X (batch, p), it computes:
      - symmetric attention weights a_{ij}(X)
      - pairwise interaction functions psi_{ij}(x_i, x_j)
      - aggregated interaction effect: sum_{i<j} a_{ij} * psi_{ij}

    This is intentionally small/POC-focused (good enough for S4 simulations).
    """

    def __init__(
        self,
        p: int,
        embed_dim: int = 16,
        pair_hidden_dim: int = 32,
        symmetric_psi: bool = True,
        attn_temperature: float = 1.0,
    ):
        super().__init__()
        if p <= 1:
            raise ValueError("p must be >= 2 for interactions")
        self.p = int(p)
        self.embed_dim = int(embed_dim)
        self.symmetric_psi = bool(symmetric_psi)
        self.attn_temperature = float(attn_temperature)

        # Value-dependent components (shared across exposures)
        self.query_x = nn.Linear(1, self.embed_dim)
        self.key_x = nn.Linear(1, self.embed_dim)
        # Exposure identity embeddings so attention can learn pair-specific structure
        self.query_id = nn.Embedding(self.p, self.embed_dim)
        self.key_id = nn.Embedding(self.p, self.embed_dim)
        self.pair_net = nn.Sequential(
            nn.Linear(2, int(pair_hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(pair_hidden_dim), 1),
        )

        pairs = [(i, j) for i in range(self.p) for j in range(i + 1, self.p)]
        self.register_buffer("pair_i", torch.tensor([i for i, _ in pairs], dtype=torch.long))
        self.register_buffer("pair_j", torch.tensor([j for _, j in pairs], dtype=torch.long))

    def _attn_sym(self, X: torch.Tensor) -> torch.Tensor:
        # X: (batch, p)
        ids = torch.arange(self.p, device=X.device)
        Q = self.query_x(X.unsqueeze(-1)) + self.query_id(ids).unsqueeze(0)  # (batch, p, d)
        K = self.key_x(X.unsqueeze(-1)) + self.key_id(ids).unsqueeze(0)  # (batch, p, d)

        temp = max(1e-6, float(self.attn_temperature))
        scores = torch.matmul(Q, K.transpose(1, 2)) / (math.sqrt(float(self.embed_dim)) * temp)  # (batch, p, p)

        diag = torch.eye(self.p, device=X.device, dtype=torch.bool).unsqueeze(0)  # (1, p, p)
        scores = scores.masked_fill(diag, float("-inf"))
        attn = torch.softmax(scores, dim=-1)  # row-stochastic
        return 0.5 * (attn + attn.transpose(1, 2))  # symmetric

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if X.ndim != 2 or X.shape[1] != self.p:
            raise ValueError(f"X must have shape (batch, {self.p}), got {tuple(X.shape)}")

        attn_sym = self._attn_sym(X)  # (batch, p, p)
        w = attn_sym[:, self.pair_i, self.pair_j]  # (batch, n_pairs)

        xi = X[:, self.pair_i]  # (batch, n_pairs)
        xj = X[:, self.pair_j]  # (batch, n_pairs)
        pair_in = torch.stack([xi, xj], dim=-1)  # (batch, n_pairs, 2)
        psi = self.pair_net(pair_in.reshape(-1, 2)).reshape(X.shape[0], -1)  # (batch, n_pairs)

        if self.symmetric_psi:
            pair_in2 = torch.stack([xj, xi], dim=-1)  # (batch, n_pairs, 2)
            psi2 = self.pair_net(pair_in2.reshape(-1, 2)).reshape(X.shape[0], -1)
            psi = 0.5 * (psi + psi2)

        return (w * psi).sum(dim=1)  # (batch,)

    @torch.no_grad()
    def attention_mean(self, X: torch.Tensor) -> torch.Tensor:
        """
        Mean symmetric attention matrix across a batch: (p, p).
        """
        if X.ndim != 2 or X.shape[1] != self.p:
            raise ValueError(f"X must have shape (batch, {self.p}), got {tuple(X.shape)}")
        return self._attn_sym(X).mean(dim=0)
