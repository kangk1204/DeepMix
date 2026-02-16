from __future__ import annotations

import math

try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError as e:  # pragma: no cover
    raise ModuleNotFoundError(
        "deepmix.models requires PyTorch. Create a venv and `pip install torch`."
    ) from e


class _DropPath(nn.Module):
    """
    Per-sample stochastic depth for residual branches.
    """

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        p = float(drop_prob)
        if p < 0.0 or p >= 1.0:
            raise ValueError("drop_prob must be in [0, 1)")
        self.drop_prob = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or (not self.training):
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rnd = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        mask = torch.floor(rnd)
        return x * mask / keep_prob


class _ChemicalAttentionBlock(nn.Module):
    """
    Transformer block that preserves per-chemical token structure.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ff_mult: float = 2.0,
        dropout: float = 0.1,
        drop_path_rate: float = 0.0,
        layer_scale_init: float = 1.0,
    ):
        super().__init__()
        if float(drop_path_rate) < 0.0 or float(drop_path_rate) >= 1.0:
            raise ValueError("drop_path_rate must be in [0, 1)")
        if float(layer_scale_init) < 0.0:
            raise ValueError("layer_scale_init must be >= 0")
        ff_hidden = max(int(round(float(ff_mult) * int(d_model))), int(d_model))
        self.attn = nn.MultiheadAttention(
            embed_dim=int(d_model),
            num_heads=int(n_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.drop_path1 = _DropPath(float(drop_path_rate))
        self.drop_path2 = _DropPath(float(drop_path_rate))
        self.norm1 = nn.LayerNorm(int(d_model))
        self.ffn = nn.Sequential(
            nn.Linear(int(d_model), ff_hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(ff_hidden, int(d_model)),
            nn.Dropout(float(dropout)),
        )
        self.norm2 = nn.LayerNorm(int(d_model))
        self.gamma_attn = (
            nn.Parameter(torch.full((int(d_model),), float(layer_scale_init), dtype=torch.float32))
            if float(layer_scale_init) > 0.0
            else None
        )
        self.gamma_ffn = (
            nn.Parameter(torch.full((int(d_model),), float(layer_scale_init), dtype=torch.float32))
            if float(layer_scale_init) > 0.0
            else None
        )

    def forward(self, x: torch.Tensor, *, need_weights: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        attn_out, attn_w = self.attn(
            x,
            x,
            x,
            need_weights=bool(need_weights),
            average_attn_weights=False,
        )
        if self.gamma_attn is not None:
            attn_out = attn_out * self.gamma_attn.view(1, 1, -1)
        x = self.norm1(x + self.drop_path1(attn_out))
        ffn_out = self.ffn(x)
        if self.gamma_ffn is not None:
            ffn_out = ffn_out * self.gamma_ffn.view(1, 1, -1)
        x = self.norm2(x + self.drop_path2(ffn_out))
        return x, attn_w


class EMTRegressor(nn.Module):
    """
    Explainable Mixture Transformer (EMT).

    - Each exposure is a token.
    - Self-attention learns cross-chemical interactions.
    - Final output is additive over token contributions for decomposition.
    """

    def __init__(
        self,
        p: int,
        k: int = 0,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_mult: float = 2.0,
        dropout: float = 0.1,
        descriptor_matrix: torch.Tensor | None = None,
        token_bin_count: int = 1,
        use_vsn: bool = False,
        vsn_hidden: int = 32,
        attention_l1_weight: float = 0.0,
        gate_l1_weight: float = 0.0,
        monotonicity_weight: float = 0.0,
        monotonicity_delta: float = 0.05,
        use_cnn_stem: bool = False,
        cnn_kernel_size: int = 3,
        use_cross_attention: bool = False,
        use_cls_token: bool = True,
        use_pairwise_head: bool = True,
        pairwise_rank: int = 16,
        pairwise_l1_weight: float = 0.0,
        pairwise_topk: int = 0,
        pairwise_symmetric_forward: bool = True,
        pairwise_symmetry_weight: float = 0.0,
        use_mixture_gate: bool = True,
        mixture_gate_hidden: int = 32,
        use_anchor_gate: bool = False,
        anchor_gate_hidden: int = 32,
        token_dropout_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        layer_scale_init: float = 1.0,
        gate_entropy_weight: float = 0.0,
        anchor_gate_entropy_weight: float = 0.0,
        component_balance_weight: float = 0.0,
        component_balance_target: float = 0.5,
        *,
        interactions: bool = True,
    ):
        super().__init__()
        if p <= 0:
            raise ValueError("p must be positive")
        if k < 0:
            raise ValueError("k must be >= 0")
        if int(d_model) <= 0:
            raise ValueError("d_model must be > 0")
        if int(n_heads) <= 0:
            raise ValueError("n_heads must be > 0")
        if int(d_model) % int(n_heads) != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if int(n_layers) <= 0:
            raise ValueError("n_layers must be > 0")
        if float(dropout) < 0.0 or float(dropout) >= 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if int(token_bin_count) < 1:
            raise ValueError("token_bin_count must be >= 1")
        if int(vsn_hidden) <= 0:
            raise ValueError("vsn_hidden must be > 0")
        if float(attention_l1_weight) < 0.0:
            raise ValueError("attention_l1_weight must be >= 0")
        if float(gate_l1_weight) < 0.0:
            raise ValueError("gate_l1_weight must be >= 0")
        if float(monotonicity_weight) < 0.0:
            raise ValueError("monotonicity_weight must be >= 0")
        if float(monotonicity_delta) <= 0.0:
            raise ValueError("monotonicity_delta must be > 0")
        if int(cnn_kernel_size) <= 0 or int(cnn_kernel_size) % 2 == 0:
            raise ValueError("cnn_kernel_size must be an odd positive integer")
        if int(pairwise_rank) <= 0:
            raise ValueError("pairwise_rank must be > 0")
        if float(pairwise_l1_weight) < 0.0:
            raise ValueError("pairwise_l1_weight must be >= 0")
        if int(pairwise_topk) < 0:
            raise ValueError("pairwise_topk must be >= 0")
        if float(token_dropout_rate) < 0.0 or float(token_dropout_rate) >= 1.0:
            raise ValueError("token_dropout_rate must be in [0, 1)")
        if float(drop_path_rate) < 0.0 or float(drop_path_rate) >= 1.0:
            raise ValueError("drop_path_rate must be in [0, 1)")
        if float(layer_scale_init) < 0.0:
            raise ValueError("layer_scale_init must be >= 0")
        if float(pairwise_symmetry_weight) < 0.0:
            raise ValueError("pairwise_symmetry_weight must be >= 0")
        if int(mixture_gate_hidden) <= 0:
            raise ValueError("mixture_gate_hidden must be > 0")
        if int(anchor_gate_hidden) <= 0:
            raise ValueError("anchor_gate_hidden must be > 0")
        if float(gate_entropy_weight) < 0.0:
            raise ValueError("gate_entropy_weight must be >= 0")
        if float(anchor_gate_entropy_weight) < 0.0:
            raise ValueError("anchor_gate_entropy_weight must be >= 0")
        if float(component_balance_weight) < 0.0:
            raise ValueError("component_balance_weight must be >= 0")
        if float(component_balance_target) < 0.0 or float(component_balance_target) > 1.0:
            raise ValueError("component_balance_target must be in [0,1]")

        self.p = int(p)
        self.k = int(k)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.ff_mult = float(ff_mult)
        self.dropout = float(dropout)
        self.interactions = bool(interactions)
        self.descriptor_dim = 0
        self.token_bin_count = int(token_bin_count)
        self.use_vsn = bool(use_vsn)
        self.vsn_hidden = int(vsn_hidden)
        self.attention_l1_weight = float(attention_l1_weight)
        self.gate_l1_weight = float(gate_l1_weight)
        self.monotonicity_weight = float(monotonicity_weight)
        self.monotonicity_delta = float(monotonicity_delta)
        self.use_cnn_stem = bool(use_cnn_stem)
        self.cnn_kernel_size = int(cnn_kernel_size)
        self.use_cross_attention = bool(use_cross_attention) and (self.k > 0)
        self.use_cls_token = bool(use_cls_token)
        self.use_pairwise_head = bool(use_pairwise_head) and (self.p >= 2)
        self.pairwise_rank = int(pairwise_rank)
        self.pairwise_l1_weight = float(pairwise_l1_weight)
        self.pairwise_topk = int(pairwise_topk)
        self.pairwise_symmetric_forward = bool(pairwise_symmetric_forward)
        self.pairwise_symmetry_weight = float(pairwise_symmetry_weight)
        self.use_mixture_gate = bool(use_mixture_gate) and self.use_cls_token
        self.mixture_gate_hidden = int(mixture_gate_hidden)
        self.use_anchor_gate = bool(use_anchor_gate) and self.use_cls_token
        self.anchor_gate_hidden = int(anchor_gate_hidden)
        self.token_dropout_rate = float(token_dropout_rate)
        self.drop_path_rate = float(drop_path_rate)
        self.layer_scale_init = float(layer_scale_init)
        self.gate_entropy_weight = float(gate_entropy_weight)
        self.anchor_gate_entropy_weight = float(anchor_gate_entropy_weight)
        self.component_balance_weight = float(component_balance_weight)
        self.component_balance_target = float(component_balance_target)

        self.value_proj = nn.Linear(1, self.d_model)
        self.chem_id_embed = nn.Embedding(self.p, self.d_model)
        self.bin_embed = nn.Embedding(self.token_bin_count, self.d_model) if self.token_bin_count > 1 else None
        self.descriptor_proj: nn.Module | None = None
        if descriptor_matrix is not None:
            desc = torch.as_tensor(descriptor_matrix, dtype=torch.float32)
            if desc.ndim != 2 or desc.shape[0] != self.p:
                raise ValueError(f"descriptor_matrix must have shape ({self.p}, d), got {tuple(desc.shape)}")
            self.descriptor_dim = int(desc.shape[1])
            self.descriptor_proj = nn.Linear(self.descriptor_dim, self.d_model, bias=False)
            self.register_buffer("descriptor_matrix", desc)
        else:
            self.register_buffer("descriptor_matrix", torch.zeros((self.p, 0), dtype=torch.float32))
        self.vsn_gate = (
            nn.Sequential(
                nn.Linear(self.d_model, self.vsn_hidden),
                nn.SiLU(),
                nn.Linear(self.vsn_hidden, 1),
            )
            if self.use_vsn
            else None
        )
        self.cnn_stem = (
            nn.Conv1d(
                in_channels=self.d_model,
                out_channels=self.d_model,
                kernel_size=self.cnn_kernel_size,
                padding=self.cnn_kernel_size // 2,
            )
            if self.use_cnn_stem
            else None
        )
        self.cross_query = (
            nn.Sequential(
                nn.Linear(self.k, self.d_model),
                nn.SiLU(),
                nn.Linear(self.d_model, self.d_model),
            )
            if self.use_cross_attention
            else None
        )
        self.cross_attn = (
            nn.MultiheadAttention(
                embed_dim=self.d_model,
                num_heads=self.n_heads,
                dropout=self.dropout,
                batch_first=True,
            )
            if self.use_cross_attention
            else None
        )
        self.cross_out = nn.Linear(self.d_model, 1, bias=False) if self.use_cross_attention else None
        self.embed_dropout = nn.Dropout(self.dropout)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.d_model)) if self.use_cls_token else None
        if self.n_layers == 1:
            block_drop_rates = [float(self.drop_path_rate)]
        else:
            block_drop_rates = [
                float(self.drop_path_rate) * (float(i) / float(max(1, self.n_layers - 1)))
                for i in range(self.n_layers)
            ]
        self.blocks = nn.ModuleList(
            [
                _ChemicalAttentionBlock(
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    ff_mult=self.ff_mult,
                    dropout=self.dropout,
                    drop_path_rate=float(block_drop_rates[i]),
                    layer_scale_init=float(self.layer_scale_init),
                )
                for i in range(self.n_layers)
            ]
        )
        # Additive readout over per-chemical token states for decomposition.
        self.token_probe = nn.Linear(self.d_model, 1, bias=False)
        self.cls_probe = nn.Linear(self.d_model, 1, bias=False) if self.use_cls_token else None
        self.pair_u = nn.Linear(self.d_model, self.pairwise_rank, bias=False) if self.use_pairwise_head else None
        self.pair_v = nn.Linear(self.d_model, self.pairwise_rank, bias=False) if self.use_pairwise_head else None
        self.pair_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32)) if self.use_pairwise_head else None
        self.mixture_gate = (
            nn.Sequential(
                nn.Linear(self.d_model + self.k, self.mixture_gate_hidden),
                nn.SiLU(),
                nn.Linear(self.mixture_gate_hidden, 1),
            )
            if self.use_mixture_gate
            else None
        )
        self.anchor_gate = (
            nn.Sequential(
                nn.Linear(self.d_model + self.k + 1, self.anchor_gate_hidden),
                nn.SiLU(),
                nn.Linear(self.anchor_gate_hidden, 1),
            )
            if self.use_anchor_gate
            else None
        )
        self.confounder_linear = nn.Linear(self.k, 1, bias=False) if self.k else None
        self.bias = nn.Parameter(torch.zeros(()))
        # Keep this attribute for compatibility with existing IMN path checks.
        self.interaction_module = None
        self._last_attn_layers: list[torch.Tensor] = []
        self._last_gate: torch.Tensor | None = None
        self._last_pair_score: torch.Tensor | None = None
        self._last_mix_gate: torch.Tensor | None = None
        self._last_anchor_gate: torch.Tensor | None = None

    def _encode_tokens(
        self,
        X: torch.Tensor,
        *,
        collect_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor], torch.Tensor | None]:
        if X.ndim != 2 or X.shape[1] != self.p:
            raise ValueError(f"X must have shape (batch, {self.p}), got {tuple(X.shape)}")
        ids = torch.arange(self.p, device=X.device)
        h = self.value_proj(X.unsqueeze(-1)) + self.chem_id_embed(ids).unsqueeze(0)
        if self.bin_embed is not None:
            x_bin = torch.clamp(torch.round(X), min=0, max=self.token_bin_count - 1).long()
            h = h + self.bin_embed(x_bin)
        if self.descriptor_proj is not None and self.descriptor_dim > 0:
            d_emb = self.descriptor_proj(self.descriptor_matrix.to(device=X.device)).unsqueeze(0)
            h = h + d_emb
        gate = None
        if self.vsn_gate is not None:
            gate = torch.sigmoid(self.vsn_gate(h))
            h = h * gate
        if self.cnn_stem is not None:
            h = h + self.cnn_stem(h.transpose(1, 2)).transpose(1, 2)
        if self.training and self.token_dropout_rate > 0.0:
            keep = 1.0 - float(self.token_dropout_rate)
            mask = torch.rand((X.shape[0], self.p, 1), device=X.device, dtype=h.dtype)
            mask = (mask < keep).to(h.dtype)
            h = h * mask / keep
        if self.cls_token is not None:
            cls = self.cls_token.expand(X.shape[0], -1, -1)
            h = torch.cat([h, cls], dim=1)
        h = self.embed_dropout(h)
        attns: list[torch.Tensor] = []
        for blk in self.blocks:
            h, aw = blk(h, need_weights=collect_attention and self.interactions)
            if collect_attention and aw is not None:
                if self.use_cls_token:
                    # Keep exposure-only attention map for interpretability.
                    attns.append(aw[:, :, : self.p, : self.p])
                else:
                    attns.append(aw)
        cls_state = h[:, self.p, :] if self.use_cls_token else None
        h_exp = h[:, : self.p, :]
        return h_exp, cls_state, attns, gate

    def _forward_components(
        self,
        X: torch.Tensor,
        C: torch.Tensor | None = None,
        anchor_prior: torch.Tensor | None = None,
        *,
        collect_for_aux: bool = False,
    ) -> dict[str, torch.Tensor]:
        h, cls_state, attns, gate = self._encode_tokens(X, collect_attention=collect_for_aux)
        self._last_attn_layers = attns if collect_for_aux else []
        self._last_gate = gate if collect_for_aux else None
        self._last_pair_score = None
        self._last_mix_gate = None
        self._last_anchor_gate = None

        token_eff = self.token_probe(h).squeeze(-1)  # (batch, p)
        y_add = token_eff.sum(dim=1)

        y_pair = y_add.new_zeros(y_add.shape)
        pairwise_score = y_add.new_zeros((X.shape[0], self.p, self.p))
        if self.pair_u is not None and self.pair_v is not None and self.pair_scale is not None:
            u = self.pair_u(h)
            v = self.pair_v(h)
            score = torch.einsum("bpr,bqr->bpq", u, v) / float(self.pairwise_rank) ** 0.5
            if self.pairwise_symmetric_forward:
                score = 0.5 * (score + score.transpose(1, 2))
            eye = torch.eye(self.p, device=score.device, dtype=score.dtype).unsqueeze(0)
            mask = 1.0 - eye
            score_offdiag = score * mask
            if self.pairwise_topk > 0:
                max_pairs = int(self.p * self.p - self.p)
                k = min(int(self.pairwise_topk), max_pairs)
                if k < max_pairs:
                    abs_flat = torch.abs(score_offdiag).reshape(score_offdiag.shape[0], -1)
                    _, idx = torch.topk(abs_flat, k=k, dim=1)
                    m_flat = torch.zeros_like(abs_flat)
                    m_flat.scatter_(1, idx, 1.0)
                    score_offdiag = score_offdiag * m_flat.reshape(score_offdiag.shape[0], self.p, self.p)
            denom = torch.clamp(mask.sum(), min=1.0)
            y_pair = self.pair_scale * torch.tanh(score_offdiag.sum(dim=(1, 2)) / denom)
            pairwise_score = score_offdiag
            if collect_for_aux:
                self._last_pair_score = score_offdiag

        y_global = y_add.new_zeros(y_add.shape)
        if self.cls_probe is not None and cls_state is not None:
            y_global = self.cls_probe(cls_state).squeeze(-1)

        mix_gate = y_add.new_ones(y_add.shape)
        y_mixture = y_add + y_pair + y_global
        if self.mixture_gate is not None and cls_state is not None:
            if self.k > 0:
                if C is None:
                    raise ValueError("Model expects confounders C but got None")
                if C.ndim != 2 or C.shape[1] != self.k:
                    raise ValueError(f"C must have shape (batch, {self.k}), got {tuple(C.shape)}")
                gate_in = torch.cat([cls_state, C], dim=1)
            else:
                gate_in = cls_state
            mix_gate = torch.sigmoid(self.mixture_gate(gate_in)).squeeze(-1)
            y_mixture = mix_gate * (y_add + y_pair) + (1.0 - mix_gate) * y_global
            if collect_for_aux:
                self._last_mix_gate = mix_gate

        y_cross = y_add.new_zeros(y_add.shape)
        if self.cross_attn is not None and self.cross_query is not None and self.cross_out is not None:
            if C is None:
                raise ValueError("Model expects confounders C but got None")
            q = self.cross_query(C).unsqueeze(1)
            cross_ctx, _ = self.cross_attn(q, h, h, need_weights=False)
            y_cross = self.cross_out(cross_ctx.squeeze(1)).squeeze(-1)

        y_conf = y_add.new_zeros(y_add.shape)
        if self.confounder_linear is not None:
            if C is None:
                raise ValueError("Model expects confounders C but got None")
            if C.ndim != 2 or C.shape[1] != self.k:
                raise ValueError(f"C must have shape (batch, {self.k}), got {tuple(C.shape)}")
            y_conf = self.confounder_linear(C).squeeze(-1)

        y_total = y_mixture + y_cross + y_conf + self.bias
        anchor_gate = y_add.new_ones(y_total.shape)
        anchor_prior_vec = None
        if anchor_prior is not None:
            if anchor_prior.ndim == 2 and anchor_prior.shape[1] == 1:
                anchor_prior_vec = anchor_prior.reshape(-1)
            elif anchor_prior.ndim == 1:
                anchor_prior_vec = anchor_prior
            else:
                raise ValueError("anchor_prior must have shape (batch,) or (batch,1)")
            if anchor_prior_vec.shape[0] != y_total.shape[0]:
                raise ValueError("anchor_prior batch size must match X")
            anchor_prior_vec = anchor_prior_vec.to(device=y_total.device, dtype=y_total.dtype)
        if self.anchor_gate is not None and cls_state is not None and anchor_prior_vec is not None:
            anc = anchor_prior_vec.unsqueeze(-1)
            if self.k > 0:
                if C is None:
                    raise ValueError("Model expects confounders C but got None")
                gate_in = torch.cat([cls_state, C, anc], dim=1)
            else:
                gate_in = torch.cat([cls_state, anc], dim=1)
            anchor_gate = torch.sigmoid(self.anchor_gate(gate_in)).squeeze(-1)
            y_total = anchor_gate * y_total + (1.0 - anchor_gate) * anchor_prior_vec
            if collect_for_aux:
                self._last_anchor_gate = anchor_gate

        return {
            "token_effects": token_eff,
            "pairwise_score": pairwise_score,
            "mix_gate": mix_gate,
            "anchor_gate": anchor_gate,
            "y_add": y_add,
            "y_pair": y_pair,
            "y_global": y_global,
            "y_mixture": y_mixture,
            "y_cross": y_cross,
            "y_confounder": y_conf,
            "y_anchor_prior": y_total.new_zeros(y_total.shape) if anchor_prior_vec is None else anchor_prior_vec,
            "y_bias": torch.ones_like(y_total) * self.bias,
            "y_total": y_total,
        }

    def forward(
        self,
        X: torch.Tensor,
        C: torch.Tensor | None = None,
        anchor_prior: torch.Tensor | None = None,
    ) -> torch.Tensor:
        collect_for_aux = self.training and (
            self.attention_l1_weight > 0.0
            or self.gate_l1_weight > 0.0
            or self.pairwise_l1_weight > 0.0
            or self.pairwise_symmetry_weight > 0.0
            or self.gate_entropy_weight > 0.0
            or self.anchor_gate_entropy_weight > 0.0
            or self.component_balance_weight > 0.0
        )
        comps = self._forward_components(X, C, anchor_prior=anchor_prior, collect_for_aux=collect_for_aux)
        return comps["y_total"].reshape(-1)

    @torch.no_grad()
    def predict(
        self,
        X: torch.Tensor | list | tuple | object,
        C: torch.Tensor | list | tuple | object | None,
        device: str,
        anchor_prior: torch.Tensor | list | tuple | object | None = None,
    ) -> torch.Tensor:
        from .imn_regressor import _resolve_device

        self.eval()
        dev = _resolve_device(device)
        X_t = torch.as_tensor(X, dtype=torch.float32, device=dev)
        C_t = None if C is None else torch.as_tensor(C, dtype=torch.float32, device=dev)
        A_t = None if anchor_prior is None else torch.as_tensor(anchor_prior, dtype=torch.float32, device=dev)
        y = self.forward(X_t, C_t, anchor_prior=A_t)
        return y.detach().cpu().numpy().astype(float)

    @torch.no_grad()
    def predict_components(
        self,
        X: torch.Tensor | list | tuple | object,
        C: torch.Tensor | list | tuple | object | None,
        device: str,
        anchor_prior: torch.Tensor | list | tuple | object | None = None,
    ) -> dict[str, object]:
        from .imn_regressor import _resolve_device

        self.eval()
        dev = _resolve_device(device)
        X_t = torch.as_tensor(X, dtype=torch.float32, device=dev)
        C_t = None if C is None else torch.as_tensor(C, dtype=torch.float32, device=dev)
        A_t = None if anchor_prior is None else torch.as_tensor(anchor_prior, dtype=torch.float32, device=dev)
        comps = self._forward_components(X_t, C_t, anchor_prior=A_t, collect_for_aux=False)
        out: dict[str, object] = {}
        for k, v in comps.items():
            out[k] = v.detach().cpu().numpy().astype(float)
        out["attention_rollout_mean"] = self.attention_mean(X_t).detach().cpu().numpy().astype(float)
        return out

    @torch.no_grad()
    def attention_mean(self, X: torch.Tensor) -> torch.Tensor:
        """
        Attention rollout matrix (p, p) aggregated across layers and heads.
        """
        self.eval()
        _, _, attn_layers, _ = self._encode_tokens(X, collect_attention=True)
        if not attn_layers:
            eye = torch.eye(self.p, device=X.device, dtype=X.dtype)
            return eye

        mats: list[torch.Tensor] = []
        for aw in attn_layers:
            a = aw.mean(dim=1).mean(dim=0)  # (p, p)
            eye = torch.eye(self.p, device=a.device, dtype=a.dtype)
            a = a + eye
            a = a / torch.clamp(a.sum(dim=-1, keepdim=True), min=1e-12)
            mats.append(a)

        rollout = torch.eye(self.p, device=mats[0].device, dtype=mats[0].dtype)
        for a in mats:
            rollout = a @ rollout
        rollout = 0.5 * (rollout + rollout.T)
        return rollout

    @torch.no_grad()
    def token_effect_mean(self, X: torch.Tensor, C: torch.Tensor | None = None) -> torch.Tensor:
        h, _, _, _ = self._encode_tokens(X, collect_attention=False)
        return self.token_probe(h).squeeze(-1).mean(dim=0)

    @torch.no_grad()
    def pairwise_effect_mean(self, X: torch.Tensor, C: torch.Tensor | None = None) -> torch.Tensor:
        comps = self._forward_components(X, C, collect_for_aux=False)
        score = comps["pairwise_score"]  # (batch, p, p)
        m = torch.mean(torch.abs(score), dim=0)
        return 0.5 * (m + m.T)

    def auxiliary_loss(
        self,
        X: torch.Tensor,
        C: torch.Tensor | None = None,
        anchor_prior: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loss = X.new_zeros(())
        if self.attention_l1_weight > 0.0 and self._last_attn_layers:
            eye = torch.eye(self.p, device=X.device, dtype=X.dtype).view(1, 1, self.p, self.p)
            mask = 1.0 - eye
            attn_l1 = X.new_zeros(())
            for aw in self._last_attn_layers:
                attn_l1 = attn_l1 + torch.mean(torch.abs(aw * mask))
            loss = loss + self.attention_l1_weight * (attn_l1 / float(len(self._last_attn_layers)))
        if self.gate_l1_weight > 0.0 and self._last_gate is not None:
            loss = loss + self.gate_l1_weight * torch.mean(torch.abs(self._last_gate))
        if self.pairwise_l1_weight > 0.0 and self._last_pair_score is not None:
            loss = loss + self.pairwise_l1_weight * torch.mean(torch.abs(self._last_pair_score))
        if self.pairwise_symmetry_weight > 0.0 and self._last_pair_score is not None:
            sym = torch.mean(torch.abs(self._last_pair_score - self._last_pair_score.transpose(1, 2)))
            loss = loss + self.pairwise_symmetry_weight * sym
        if self.gate_entropy_weight > 0.0 and self._last_mix_gate is not None:
            g = torch.clamp(self._last_mix_gate, min=1e-6, max=1.0 - 1e-6)
            entropy = -(g * torch.log(g) + (1.0 - g) * torch.log(1.0 - g)).mean()
            max_entropy = float(math.log(2.0))
            loss = loss + self.gate_entropy_weight * (max_entropy - entropy)
        if self.anchor_gate_entropy_weight > 0.0 and self._last_anchor_gate is not None:
            ag = torch.clamp(self._last_anchor_gate, min=1e-6, max=1.0 - 1e-6)
            aent = -(ag * torch.log(ag) + (1.0 - ag) * torch.log(1.0 - ag)).mean()
            max_entropy = float(math.log(2.0))
            loss = loss + self.anchor_gate_entropy_weight * (max_entropy - aent)
        if self.component_balance_weight > 0.0 and self._last_mix_gate is not None:
            target = float(self.component_balance_target)
            bal = torch.mean((self._last_mix_gate - target) ** 2)
            loss = loss + self.component_balance_weight * bal
        if self.monotonicity_weight > 0.0:
            y0 = self.forward(X, C, anchor_prior=anchor_prior)
            y1 = self.forward(X + float(self.monotonicity_delta), C, anchor_prior=anchor_prior)
            mono = torch.relu(-(y1 - y0)).mean()
            loss = loss + self.monotonicity_weight * mono
        return loss
