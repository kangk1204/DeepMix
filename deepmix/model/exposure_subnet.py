"""
Per-exposure subnet bank: each exposure x_j passes through its own MLP.

Two implementations:
  * ``ExposureSubnetBank`` (default, "per_feature" mode): one independent MLP
    per feature, stacked via ``torch.einsum`` for GPU efficiency.
  * ``SharedExposureSubnet`` ("shared" mode): single MLP applied per feature
    plus a learnable per-feature identity embedding. Enables meta-pretraining
    across tasks with varying ``p`` (the shared weights generalize).

Use ``copy_shared_into_bank`` to materialize a shared model into a
per-feature bank prior to fine-tune, so the existing selection / gate
machinery works unchanged.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class ExposureSubnet(nn.Module):
    """MLP for a single exposure (kept for backward compatibility / tests).

    1 → hidden_dim → SiLU → ... → d_embed
    """

    def __init__(
        self,
        d_embed: int = 16,
        hidden_dim: int = 32,
        n_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if dropout < 0.0 or dropout >= 1.0:
            raise ValueError("dropout must be in [0, 1)")

        layers: list[nn.Module] = []
        in_dim = 1
        for _ in range(n_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.SiLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, d_embed))
        self.net = nn.Sequential(*layers)

    def forward(self, x_j: torch.Tensor) -> torch.Tensor:
        return self.net(x_j)


class ExposureSubnetBank(nn.Module):
    """
    Vectorized bank of `p` independent MLPs: X (batch, p) → H (batch, p, d_embed).

    Each feature j has its own weight matrices W^{(j)}_\\ell and bias b^{(j)}_\\ell.
    Implementation stacks parameters across the feature axis and uses
    ``torch.einsum`` to compute all subnets in one batched operation.

    Parameters
    ----------
    p : int
        Number of exposures.
    d_embed : int
        Per-exposure embedding dimension.
    hidden_dim : int
        Hidden layer width per subnet.
    n_layers : int
        Number of hidden layers per subnet (>= 1).
    dropout : float
        Dropout applied between hidden layers (same rate for all features).
    """

    def __init__(
        self,
        p: int,
        d_embed: int = 16,
        hidden_dim: int = 32,
        n_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if p <= 0:
            raise ValueError(f"p must be positive, got {p}")
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if dropout < 0.0 or dropout >= 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.p = int(p)
        self.d_embed = int(d_embed)
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        self.dropout_p = float(dropout)

        # Hidden layers. Layer 0 takes 1 input, later layers take `hidden_dim`.
        self.hidden_W = nn.ParameterList()
        self.hidden_b = nn.ParameterList()
        for ell in range(n_layers):
            in_dim = 1 if ell == 0 else hidden_dim
            W = nn.Parameter(torch.empty(self.p, in_dim, hidden_dim))
            b = nn.Parameter(torch.zeros(self.p, hidden_dim))
            self.hidden_W.append(W)
            self.hidden_b.append(b)

        # Output projection: hidden_dim → d_embed
        self.out_W = nn.Parameter(torch.empty(self.p, hidden_dim, d_embed))
        self.out_b = nn.Parameter(torch.zeros(self.p, d_embed))

        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for W in self.hidden_W:
            nn.init.kaiming_uniform_(W, a=math.sqrt(5), mode="fan_in", nonlinearity="linear")
        nn.init.kaiming_uniform_(self.out_W, a=math.sqrt(5), mode="fan_in", nonlinearity="linear")
        for b in self.hidden_b:
            nn.init.zeros_(b)
        nn.init.zeros_(self.out_b)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        X : Tensor (batch, p)

        Returns
        -------
        H : Tensor (batch, p, d_embed)
        """
        if X.ndim != 2 or X.shape[1] != self.p:
            raise ValueError(f"Expected X of shape (batch, {self.p}), got {tuple(X.shape)}")

        # Start with (batch, p, 1)
        h = X.unsqueeze(-1)
        for ell in range(self.n_layers):
            # einsum: h(b,p,i) @ W(p,i,o) -> (b,p,o); add b(p,o)
            h = torch.einsum("bpi,pio->bpo", h, self.hidden_W[ell]) + self.hidden_b[ell]
            h = self.act(h)
            h = self.dropout(h)
        h = torch.einsum("bpi,pio->bpo", h, self.out_W) + self.out_b
        return h  # (batch, p, d_embed)

    def extra_repr(self) -> str:
        return f"p={self.p}, d_embed={self.d_embed}, hidden_dim={self.hidden_dim}, n_layers={self.n_layers}"


# ---------------------------------------------------------------------------
# Shared-weight variant for meta-pretraining
# ---------------------------------------------------------------------------


class SharedExposureSubnet(nn.Module):
    """
    Single MLP applied per-feature, plus a learnable ``feature_id`` embedding
    appended to the scalar input. One set of shared weights generalizes
    across arbitrary ``p`` (up to ``p_max``), enabling a single prior
    checkpoint to warm-start any per-dataset fine-tune.

    At inference / fine-tune time, call :meth:`materialize_per_feature(p)` to
    produce an :class:`ExposureSubnetBank` whose weights are copies of the
    shared MLP. This preserves the exact semantics of the downstream gate
    module + selection API.

    Parameters
    ----------
    d_embed : int
        Output embedding dimension (matches ``ExposureSubnetBank``).
    hidden_dim : int
        Hidden width of the shared MLP.
    n_layers : int
        Number of hidden layers (>= 1).
    feature_id_dim : int
        Dimension of the learnable per-feature ID embedding concatenated to
        the scalar input before the shared MLP.
    p_max : int
        Maximum number of features supported by the feature-ID table.
    dropout : float
        Dropout between hidden layers (same rate for all features).
    """

    def __init__(
        self,
        d_embed: int = 16,
        hidden_dim: int = 32,
        n_layers: int = 2,
        feature_id_dim: int = 8,
        p_max: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if dropout < 0.0 or dropout >= 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if p_max <= 0:
            raise ValueError("p_max must be positive")

        self.d_embed = int(d_embed)
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        self.feature_id_dim = int(feature_id_dim)
        self.p_max = int(p_max)
        self.dropout_p = float(dropout)

        # Shared MLP: (1 + feature_id_dim) → hidden → ... → d_embed
        in_dim = 1 + self.feature_id_dim
        self.hidden_W = nn.ParameterList()
        self.hidden_b = nn.ParameterList()
        for ell in range(n_layers):
            fan_in = in_dim if ell == 0 else hidden_dim
            W = nn.Parameter(torch.empty(fan_in, hidden_dim))
            b = nn.Parameter(torch.zeros(hidden_dim))
            self.hidden_W.append(W)
            self.hidden_b.append(b)
        self.out_W = nn.Parameter(torch.empty(hidden_dim, d_embed))
        self.out_b = nn.Parameter(torch.zeros(d_embed))

        # Per-feature ID embedding (lookup table)
        self.feature_id_embed = nn.Embedding(p_max, feature_id_dim)

        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for W in self.hidden_W:
            nn.init.kaiming_uniform_(W, a=math.sqrt(5), mode="fan_in", nonlinearity="linear")
        nn.init.kaiming_uniform_(self.out_W, a=math.sqrt(5), mode="fan_in", nonlinearity="linear")
        for b in self.hidden_b:
            nn.init.zeros_(b)
        nn.init.zeros_(self.out_b)
        nn.init.normal_(self.feature_id_embed.weight, std=0.02)

    def forward(
        self,
        X: torch.Tensor,
        feature_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        X : Tensor (batch, p)
        feature_ids : LongTensor (p,) or None
            Indices into the feature-ID embedding table. If None, uses
            ``torch.arange(p)`` (i.e., each feature keeps its positional ID).

        Returns
        -------
        H : Tensor (batch, p, d_embed)
        """
        if X.ndim != 2:
            raise ValueError(f"Expected X of shape (batch, p), got {tuple(X.shape)}")
        batch, p = X.shape
        if p > self.p_max:
            raise ValueError(f"p={p} exceeds p_max={self.p_max}")

        if feature_ids is None:
            feature_ids = torch.arange(p, device=X.device)
        if feature_ids.shape[0] != p:
            raise ValueError("feature_ids length must equal p")

        # (p, feature_id_dim) → (1, p, feature_id_dim) → broadcast to (batch, p, feature_id_dim)
        fid = self.feature_id_embed(feature_ids)  # (p, feature_id_dim)
        fid = fid.unsqueeze(0).expand(batch, -1, -1)  # (batch, p, feature_id_dim)

        # Concatenate scalar value + feature-ID embedding
        h = torch.cat([X.unsqueeze(-1), fid], dim=-1)  # (batch, p, 1 + feature_id_dim)

        for ell in range(self.n_layers):
            # (batch, p, fan_in) @ (fan_in, hidden) → (batch, p, hidden)
            h = h @ self.hidden_W[ell] + self.hidden_b[ell]
            h = self.act(h)
            h = self.dropout(h)
        h = h @ self.out_W + self.out_b
        return h

    def materialize_per_feature(
        self,
        p: int,
        feature_ids: torch.Tensor | None = None,
    ) -> ExposureSubnetBank:
        """
        Construct an :class:`ExposureSubnetBank` whose per-feature weights
        are initialized from this shared model, so that the resulting bank
        is numerically equivalent to ``self.forward`` at initialization.

        The bank's first hidden layer folds the feature-ID embedding into
        per-feature biases (since the scalar input is always fed through a
        constant shared ``W``). Subsequent layers are shared and duplicated
        across features.

        Parameters
        ----------
        p : int
            Number of features to materialize.
        feature_ids : LongTensor (p,) or None
            Which feature IDs to use for each slot (default: arange(p)).
        """
        if p > self.p_max:
            raise ValueError(f"p={p} exceeds p_max={self.p_max}")
        if feature_ids is None:
            feature_ids = torch.arange(p)

        bank = ExposureSubnetBank(
            p=p,
            d_embed=self.d_embed,
            hidden_dim=self.hidden_dim,
            n_layers=self.n_layers,
            dropout=self.dropout_p,
        )

        with torch.no_grad():
            # Layer 0: shared W is (1 + feature_id_dim, hidden). Split into
            # W_x (for the scalar) and W_id (for the ID). For feature j with
            # embedding e_j, the per-feature first-layer behaves as
            #   h0_j = SiLU(W_x * x_j + (b0 + W_id @ e_j))
            # so the bank's per-feature weights for layer 0 are:
            #   W^{(j)}_0 = W_x  (shape: (1, hidden), same for all j)
            #   b^{(j)}_0 = b0 + W_id @ e_j
            W0 = self.hidden_W[0]  # (1 + feature_id_dim, hidden)
            W_x = W0[:1, :]  # (1, hidden)
            W_id = W0[1:, :]  # (feature_id_dim, hidden)
            b0 = self.hidden_b[0]  # (hidden,)

            # feature-ID embeddings for the requested ids
            e = self.feature_id_embed.weight[feature_ids]  # (p, feature_id_dim)

            bank.hidden_W[0].copy_(W_x.unsqueeze(0).expand(p, -1, -1))
            bank.hidden_b[0].copy_(b0.unsqueeze(0) + e @ W_id)

            # Layers 1..L-1: shared W, shared b, copied to every feature
            for ell in range(1, self.n_layers):
                W_l = self.hidden_W[ell]  # (hidden, hidden)
                b_l = self.hidden_b[ell]  # (hidden,)
                bank.hidden_W[ell].copy_(W_l.unsqueeze(0).expand(p, -1, -1))
                bank.hidden_b[ell].copy_(b_l.unsqueeze(0).expand(p, -1))

            # Output projection: shared, copied to every feature
            bank.out_W.copy_(self.out_W.unsqueeze(0).expand(p, -1, -1))
            bank.out_b.copy_(self.out_b.unsqueeze(0).expand(p, -1))

        return bank

    def extra_repr(self) -> str:
        return (
            f"d_embed={self.d_embed}, hidden_dim={self.hidden_dim}, "
            f"n_layers={self.n_layers}, p_max={self.p_max}, "
            f"feature_id_dim={self.feature_id_dim}"
        )
