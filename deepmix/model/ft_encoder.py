"""
FT-Transformer-style encoder for DeepMix v3.

Takes per-exposure embeddings H (batch, p, d_embed) and the gate vector
g (p,), adds a learnable [CLS] token, stacks `n_layers` pre-norm
transformer encoder blocks, and returns:
  - z_cls : (batch, d_out)  -- CLS representation used for prediction
  - H_out : (batch, p, d_embed) -- contextualized per-exposure embeddings

The gate vector is injected into attention *additive biases* so that closed
gates (g_j ≈ 0) cannot participate in attention, even on already-embedded
residual streams.  This is strictly stronger than merely multiplying the
input embeddings.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class FTEncoderBlock(nn.Module):
    """Pre-norm transformer encoder block with gated multi-head attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        ff_mult: int = 4,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model {d_model} not divisible by n_heads {n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.ln_attn = nn.LayerNorm(d_model)
        self.W_qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.W_out = nn.Linear(d_model, d_model, bias=True)
        self.attn_drop = nn.Dropout(dropout)

        self.ln_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_mult * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        gate_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        x : (batch, S, d_model) — sequence with [CLS] at position 0 and features at 1..p
        gate_bias : (S,) or None — additive attention bias (key dimension) in log-space
        """
        batch, S, D = x.shape
        h = self.ln_attn(x)
        qkv = self.W_qkv(h).reshape(batch, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (batch, S, n_heads, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, S, S)
        if gate_bias is not None:
            # gate_bias has shape (S,) — add to key dimension so attention
            # to closed gates is pushed to -inf.
            attn_logits = attn_logits + gate_bias.reshape(1, 1, 1, S)

        attn = torch.softmax(attn_logits, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v)  # (B, H, S, head_dim)
        out = out.transpose(1, 2).contiguous().reshape(batch, S, D)
        out = self.W_out(out)

        x = x + out
        x = x + self.ff(self.ln_ff(x))
        return x


class FTEncoder(nn.Module):
    """
    FT-Transformer-style encoder for mixture analysis.

    Parameters
    ----------
    p : int
        Number of exposures.
    q : int
        Number of covariates.
    d_embed : int
        Width of per-feature embedding (also width of encoder tokens).
    n_heads : int
        Attention heads.
    n_layers : int
        Number of transformer encoder blocks.
    d_out : int
        Dimension of output projection applied to the [CLS] token.
    dropout : float
        Dropout rate used in attention and FF.
    """

    def __init__(
        self,
        p: int,
        q: int = 0,
        d_embed: int = 32,
        n_heads: int = 4,
        n_layers: int = 3,
        d_out: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.p = int(p)
        self.q = int(q)
        self.d_embed = int(d_embed)
        self.n_layers = int(n_layers)
        self.d_out = int(d_out)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_embed))
        nn.init.normal_(self.cls_token, std=0.02)

        # Covariate tokens (one token per covariate, linear embedding)
        if q > 0:
            self.cov_w = nn.Parameter(torch.randn(q, d_embed) * 0.02)
            self.cov_b = nn.Parameter(torch.zeros(q, d_embed))
        else:
            self.cov_w = None
            self.cov_b = None

        self.blocks = nn.ModuleList(
            [FTEncoderBlock(d_embed, n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_ln = nn.LayerNorm(d_embed)
        self.head_proj = nn.Sequential(
            nn.Linear(d_embed, d_out),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def _gate_bias(self, gates: torch.Tensor) -> torch.Tensor:
        """Convert gates in [0,1] to additive attention bias (log-space)."""
        # log(gate) approaches -inf as gate -> 0, approaches 0 as gate -> 1.
        # This zeros-out attention from closed features.
        return torch.log(gates.clamp(min=1e-8))

    def forward(
        self,
        H: torch.Tensor,
        C: torch.Tensor | None = None,
        gates: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        H : Tensor (batch, p, d_embed) — already-gated per-exposure embeddings
        C : Tensor (batch, q) or None — covariates
        gates : Tensor (p,) or None — if given, used as additive attention bias

        Returns
        -------
        z : (batch, d_out)      — [CLS] projection for the prediction head
        H_out : (batch, p, d_embed) — contextualized exposure embeddings
        """
        batch = H.shape[0]

        # Build sequence: [CLS] + exposures + covariates
        cls = self.cls_token.expand(batch, -1, -1)
        tokens = [cls, H]

        if self.q > 0:
            if C is None or C.shape[1] == 0:
                cov = torch.zeros(batch, self.q, self.d_embed, device=H.device, dtype=H.dtype)
            else:
                # cov: (batch, q) → (batch, q, d_embed) via broadcast
                cov = C.unsqueeze(-1) * self.cov_w + self.cov_b
            tokens.append(cov)

        seq = torch.cat(tokens, dim=1)  # (batch, 1 + p + q, d_embed)
        S = seq.shape[1]

        # Build attention bias: cls and covariates get 0 (always visible),
        # exposures get log(gate). Shape (S,).
        if gates is not None:
            gate_bias = torch.zeros(S, device=H.device, dtype=H.dtype)
            gate_bias[1 : 1 + self.p] = self._gate_bias(gates)
        else:
            gate_bias = None

        for block in self.blocks:
            seq = block(seq, gate_bias=gate_bias)

        seq = self.final_ln(seq)
        z = self.head_proj(seq[:, 0])  # CLS
        H_out = seq[:, 1 : 1 + self.p]
        return z, H_out

    def extra_repr(self) -> str:
        return (
            f"p={self.p}, q={self.q}, d_embed={self.d_embed}, "
            f"n_layers={self.n_layers}, d_out={self.d_out}"
        )
