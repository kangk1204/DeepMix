"""
DeepMix v3: Per-exposure gated transformer with self-reconstruction regularizer.

Forward pass:
  1. H = ExposureSubnetBank(X)               — per-exposure embeddings (B, p, d_embed)
  2. H_gated, gates = gate.gate_embeddings(H)
  3. z_pred, H_ctx = FTEncoder(H_gated, C, gates)  — (B, d_out), (B, p, d_embed)
  4. Y_hat = PredictionHead(z_pred)
  5. X_hat = ReconstructionHead(H)           — ungated path (shared decoder)

Role of each component:
  * Gates → prediction path. Closed gates zero out per-feature embeddings and
    block attention, so they truly cannot influence Y_hat.
  * Reconstruction head (default mode="shared") → per-feature self-recovery.
    Each h_j decodes back to x_j via a shared decoder. **It is NOT a
    mixture-preservation constraint**: because the decoder is shared and
    per-position, x_hat_j depends only on h[:, j, :]. The reconstruction
    loss therefore acts as a representation regularizer on each exposure's
    embedding, not a pressure to "select a subset that represents the full
    mixture." (That stronger claim would require ``recon_mode="legacy"`` AND
    reconstructing from gated H; neither is the default here.)
  * Encoder → models cross-exposure interactions given open gates.

Key upgrades over v2:
  * Vectorized ExposureSubnetBank (significant speed-up for p > ~10).
  * Multi-layer transformer encoder with [CLS] token and gated attention bias.
  * Covariates are tokenized and attended to alongside exposures.
  * ``encoder`` parameter selects "ft" (new, default) or "attn" (v2 legacy).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .attention import AttentionInteraction
from .exposure_subnet import ExposureSubnetBank, SharedExposureSubnet
from .ft_encoder import FTEncoder
from .gates import FeatureGateModule
from .heads import PredictionHead, ReconstructionHead


class DeepMix(nn.Module):
    """
    DeepMix v3 model with selectable transformer encoder.

    Parameters
    ----------
    p : int
        Number of exposures.
    q : int
        Number of covariates (0 if none).
    d_embed : int
        Per-exposure embedding dimension.
    subnet_hidden : int
        Hidden width of each per-exposure MLP.
    subnet_layers : int
        Number of hidden layers per subnet.
    n_heads : int
        Attention heads.
    n_encoder_layers : int
        Number of FT-Transformer encoder blocks (only used if encoder="ft").
    d_out : int
        Encoder output dimension.
    interaction_dropout : float
        Dropout in transformer blocks.
    subnet_dropout : float
        Dropout in per-exposure MLPs.
    recon_mode : str
        "shared" (v2/v3 default) or "legacy" — selects reconstruction head mode.
    gate_temperature : float
        Hard-Concrete temperature.
    gate_gamma : float
        Hard-Concrete lower stretch bound.
    gate_zeta : float
        Hard-Concrete upper stretch bound.
    gate_init_mean : float
        Initial log-alpha for gates.
    task : str
        "regression" or "classification".
    encoder : str
        "ft" (multi-layer FT-Transformer, default) or "attn" (single-layer v2).
    hidden_dims : list[int] | None
        Ignored (kept for backward compat with config parsing).
    dropout : float
        Ignored (kept for backward compat with config parsing).
    """

    def __init__(
        self,
        p: int,
        q: int = 0,
        d_embed: int = 32,
        subnet_hidden: int = 32,
        subnet_layers: int = 2,
        n_heads: int = 4,
        n_encoder_layers: int = 3,
        d_out: int = 64,
        interaction_dropout: float = 0.2,
        subnet_dropout: float = 0.1,
        recon_mode: str = "shared",
        gate_temperature: float = 0.1,
        gate_gamma: float = -0.1,
        gate_zeta: float = 1.1,
        gate_init_mean: float = 0.0,
        task: str = "regression",
        encoder: str = "ft",
        exposure_mode: str = "per_feature",
        feature_id_dim: int = 8,
        p_max: int = 64,
        hidden_dims: list[int] | None = None,  # backward compat, ignored
        dropout: float = 0.3,  # backward compat, ignored
    ) -> None:
        super().__init__()
        self.p = int(p)
        self.q = int(q)
        self.d_embed = int(d_embed)
        self.encoder_kind = str(encoder)
        self.exposure_mode = str(exposure_mode)

        if self.exposure_mode == "per_feature":
            self.exposure_bank: nn.Module = ExposureSubnetBank(
                p=p,
                d_embed=d_embed,
                hidden_dim=subnet_hidden,
                n_layers=subnet_layers,
                dropout=subnet_dropout,
            )
        elif self.exposure_mode == "shared":
            self.exposure_bank = SharedExposureSubnet(
                d_embed=d_embed,
                hidden_dim=subnet_hidden,
                n_layers=subnet_layers,
                feature_id_dim=feature_id_dim,
                p_max=p_max,
                dropout=subnet_dropout,
            )
        else:
            raise ValueError(
                f"exposure_mode must be 'per_feature' or 'shared', got {exposure_mode!r}"
            )
        self.gate = FeatureGateModule(
            p=p,
            temperature=gate_temperature,
            gamma=gate_gamma,
            zeta=gate_zeta,
            init_mean=gate_init_mean,
        )

        if encoder == "ft":
            self.interaction = FTEncoder(
                p=p,
                q=q,
                d_embed=d_embed,
                n_heads=n_heads,
                n_layers=n_encoder_layers,
                d_out=d_out,
                dropout=interaction_dropout,
            )
        elif encoder == "attn":
            self.interaction = AttentionInteraction(
                p=p,
                q=q,
                d_embed=d_embed,
                n_heads=n_heads,
                d_out=d_out,
                dropout=interaction_dropout,
            )
        else:
            raise ValueError(f"encoder must be 'ft' or 'attn', got {encoder!r}")

        self.pred_head = PredictionHead(in_dim=d_out, task=task)
        self.recon_head = ReconstructionHead(in_dim=d_embed, p=p, mode=recon_mode)

    # ------------------------------------------------------------------

    def forward(
        self,
        X: torch.Tensor,
        C: torch.Tensor | None = None,
        feature_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        X : Tensor (batch, p)
        C : Tensor (batch, q) or None
        feature_ids : LongTensor (p,) or None
            Only used when ``exposure_mode="shared"``; selects which feature
            IDs to use for the shared embedding lookup.

        Returns
        -------
        Y_hat : Tensor (batch, 1)
        X_hat : Tensor (batch, p)
        gates : Tensor (p,)
        """
        if self.exposure_mode == "shared":
            H = self.exposure_bank(X, feature_ids=feature_ids)
        else:
            H = self.exposure_bank(X)

        # If the bank produced a different p than the gate expects (meta-
        # pretrain with variable p), bypass gating. At fine-tune time we
        # always materialize into a matching per-feature bank so this branch
        # is not taken.
        variable_p = H.shape[1] != self.gate.p
        if variable_p:
            gates = torch.ones(H.shape[1], device=H.device, dtype=H.dtype)
            H_gated = H
        else:
            H_gated, gates = self.gate.gate_embeddings(H)

        if self.encoder_kind == "ft":
            # In variable-p mode, skip gate-bias injection (which assumes
            # fixed p). The FTEncoder still handles variable sequence length.
            gates_for_enc = None if variable_p else gates
            z_pred, _ = self.interaction(H_gated, C, gates_for_enc)
        else:
            z_pred = self.interaction(H_gated, C)

        Y_hat = self.pred_head(z_pred)
        X_hat = self.recon_head(H)  # ungated path
        return Y_hat, X_hat, gates

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    def materialize_exposure_bank(
        self,
        p: int | None = None,
        feature_ids: torch.Tensor | None = None,
    ) -> None:
        """
        Convert a ``shared`` exposure subnet into a per-feature bank of
        equivalent initial weights, then swap it in. After this call the
        model runs in ``per_feature`` mode so that the gate + selection API
        works unchanged during fine-tune.
        """
        if self.exposure_mode != "shared":
            raise RuntimeError("materialize_exposure_bank requires exposure_mode='shared'")
        p_target = p if p is not None else self.p
        bank = self.exposure_bank.materialize_per_feature(p=p_target, feature_ids=feature_ids)
        device = next(self.parameters()).device
        self.exposure_bank = bank.to(device)
        self.exposure_mode = "per_feature"
        self.p = int(p_target)

    def get_gates(self) -> torch.Tensor:
        return self.gate.get_gates()

    def get_selected_features(self, threshold: float = 0.5) -> torch.Tensor:
        return self.gate.get_selected_features(threshold)

    def gate_regularization(self) -> torch.Tensor:
        return self.gate.regularization()

    def gate_bimodal_penalty(self) -> torch.Tensor:
        return self.gate.bimodal_penalty()

    def predict(
        self,
        X: torch.Tensor,
        C: torch.Tensor | None = None,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        with torch.no_grad():
            Y_hat, _, _ = self.forward(X, C)
        if was_training:
            self.train()
        return Y_hat

    # ------------------------------------------------------------------
    # Gradient-based feature importance
    # ------------------------------------------------------------------

    def grad_importance(
        self,
        X: np.ndarray | torch.Tensor,
        C: np.ndarray | torch.Tensor | None = None,
        reduction: str = "abs_mean",
    ) -> np.ndarray:
        """
        Gradient-based feature importance.

        Parameters
        ----------
        X : (n, p) array/tensor
        C : (n, q) array/tensor or None
        reduction : {'abs_mean', 'mean_abs', 'mean'}
            How to aggregate per-sample |dY/dx_j| across samples.
            - 'abs_mean' : mean_j( |mean_n( dY/dx_j )| )        (legacy; cancellable)
            - 'mean_abs' : mean_n( |dY/dx_j| )                   (recommended)
            - 'mean'     : mean_n( dY/dx_j )                     (signed)

        Returns
        -------
        importance : (p,) normalized non-negative importance (sum to 1).
        """
        device = next(self.parameters()).device
        was_training = self.training
        self.eval()

        if isinstance(X, np.ndarray):
            X_t = torch.tensor(X, dtype=torch.float32, device=device)
        else:
            X_t = X.to(device).detach()
        X_t = X_t.requires_grad_(True)

        C_t: torch.Tensor | None = None
        if C is not None:
            if isinstance(C, np.ndarray):
                C_t = torch.tensor(C, dtype=torch.float32, device=device)
            else:
                C_t = C.to(device)

        Y_hat, _, _ = self.forward(X_t, C_t)
        grads = torch.autograd.grad(
            Y_hat.sum(), X_t, retain_graph=False, create_graph=False
        )[0]  # (n, p)

        if reduction == "mean_abs":
            g = grads.abs().mean(dim=0)
        elif reduction == "abs_mean":
            g = grads.mean(dim=0).abs()
        elif reduction == "mean":
            g = grads.mean(dim=0)
        else:
            raise ValueError(f"Unknown reduction {reduction!r}")

        g = torch.clamp(g, min=0.0)
        g_np = g.detach().cpu().numpy().astype(float)

        if was_training:
            self.train()
        s = float(g_np.sum())
        if s <= 0:
            return np.zeros_like(g_np)
        return g_np / s

    def extra_repr(self) -> str:
        return f"p={self.p}, q={self.q}, d_embed={self.d_embed}, encoder={self.encoder_kind!r}"
