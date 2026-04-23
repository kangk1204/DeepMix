"""
AttentionInteraction: Multi-head self-attention over per-exposure embeddings.

Replaces the shared-MLP InteractionNetwork for the prediction path in v2.

Architecture:
  H_gated (batch, p, d_embed)
    → MultiheadAttention (self-attention over p positions)
    → Residual + LayerNorm
    → z_attn = mean-pool over positions  (batch, d_embed)
    → z_main = sum-pool over positions   (batch, d_embed)
    → concat [z_attn, z_main, C]         (batch, 2*d_embed + q)
    → MLP → z_out                        (batch, d_out)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AttentionInteraction(nn.Module):
    """
    Attention-based interaction network over per-exposure embeddings.

    Parameters
    ----------
    p : int
        Number of exposures.
    q : int
        Number of covariates (0 if none).
    d_embed : int
        Per-exposure embedding dimension (default 16).
    n_heads : int
        Number of attention heads (default 2, head_dim = d_embed // n_heads).
    d_out : int
        Output dimension (default 32).
    dropout : float
        Dropout rate (default 0.3).
    """

    def __init__(
        self,
        p: int,
        q: int = 0,
        d_embed: int = 16,
        n_heads: int = 2,
        d_out: int = 32,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.p = int(p)
        self.q = int(q)
        self.d_embed = int(d_embed)
        self.d_out = int(d_out)

        # Multi-head self-attention
        self.attn = nn.MultiheadAttention(
            embed_dim=d_embed,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ln1 = nn.LayerNorm(d_embed)

        # Feed-forward after attention (per-position)
        self.ff = nn.Sequential(
            nn.Linear(d_embed, d_embed),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.ln2 = nn.LayerNorm(d_embed)

        # Aggregation MLP: [z_attn, z_main, C] → d_out
        agg_in = 2 * d_embed + q
        self.agg = nn.Sequential(
            nn.Linear(agg_in, d_out),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_out, d_out),
        )

    def forward(
        self,
        H_gated: torch.Tensor,
        C: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        H_gated : Tensor (batch, p, d_embed)
        C       : Tensor (batch, q) or None

        Returns
        -------
        z_out : Tensor (batch, d_out)
        """
        # Self-attention + residual + LayerNorm
        attn_out, _ = self.attn(H_gated, H_gated, H_gated)
        h = self.ln1(H_gated + attn_out)

        # Feed-forward + residual + LayerNorm
        h = self.ln2(h + self.ff(h))

        # Pooling
        z_attn = h.mean(dim=1)   # (batch, d_embed) — captures interactions
        z_main = h.sum(dim=1)    # (batch, d_embed) — captures main effects

        # Concatenate with covariates
        parts = [z_attn, z_main]
        if self.q > 0:
            if C is not None and C.shape[1] > 0:
                parts.append(C)
            else:
                parts.append(torch.zeros(
                    H_gated.shape[0], self.q,
                    dtype=H_gated.dtype, device=H_gated.device,
                ))

        z = torch.cat(parts, dim=1)
        return self.agg(z)

    def extra_repr(self) -> str:
        return f"p={self.p}, q={self.q}, d_embed={self.d_embed}, d_out={self.d_out}"
