"""
DeepMixTrainer v3: training loop with 3-phase annealing, EMA, SWA, AMP,
mixup, temperature annealing, LR warmup, and early stopping.

Key improvements over v2:
  * Automatic mixed precision (``amp=True`` by default on CUDA) — faster training.
  * SWA (Stochastic Weight Averaging) option, complementing EMA.
  * Mixup now uses same lambda for X and Y which is the standard recipe.
  * Logging includes best-validation snapshot and effective gate count.
  * ``fit_ensemble`` helper for multi-seed / multi-model deep ensembling.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ..model.deepmix import DeepMix
from .losses import DeepMixLoss
from .scheduler import SparsityScheduler


@torch.no_grad()
def _ema_update(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    """Exponential Moving Average update of model parameters."""
    msd = model.state_dict()
    esd = ema_model.state_dict()
    for k, mv in msd.items():
        ev = esd[k]
        if torch.is_floating_point(ev):
            ev.mul_(decay).add_(mv.detach(), alpha=(1.0 - decay))
        else:
            ev.copy_(mv)


class DeepMixTrainer:
    """
    Manages the full training lifecycle for a DeepMix model.

    Parameters
    ----------
    model : DeepMix
    epochs : int
    lr : float
    lr_min : float
    weight_decay : float
    grad_clip : float
    batch_size : int
    val_frac : float
        Fraction of training data held out for validation / early stopping.
    early_stopping_patience : int
    scheduler_kwargs : dict
        Passed to SparsityScheduler (warmup_frac, select_frac, alpha, beta_init,
        beta_final, lambda_max, temp_init, temp_final).
    gamma : float
        Bimodality penalty weight.
    ema_decay : float
        EMA decay factor. Set 0 to disable.
    mixup_alpha : float
        Beta distribution parameter for mixup. Set 0 to disable.
    lr_warmup_epochs : int
        Number of linear warmup epochs before cosine decay.
    device : str or torch.device
    verbose : bool
    amp : bool
        Enable automatic mixed precision on CUDA.
    use_swa : bool
        Enable Stochastic Weight Averaging over Phase 3 epochs.
    swa_start_frac : float
        Fraction of total epochs at which SWA starts (default 0.8).
    seed : int | None
        If given, used to seed mixup sampling.
    """

    def __init__(
        self,
        model: DeepMix,
        epochs: int = 200,
        lr: float = 1e-3,
        lr_min: float = 1e-5,
        weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
        batch_size: int = 128,
        val_frac: float = 0.2,
        early_stopping_patience: int = 20,
        scheduler_kwargs: dict[str, Any] | None = None,
        gamma: float = 0.1,
        ema_decay: float = 0.995,
        mixup_alpha: float = 0.2,
        lr_warmup_epochs: int = 5,
        device: str | torch.device = "cpu",
        verbose: bool = True,
        amp: bool | None = None,
        use_swa: bool = True,
        swa_start_frac: float = 0.8,
        seed: int | None = None,
        mono_weight: float = 0.0,
        monotonicity_direction: Any = None,
    ) -> None:
        self.model = model
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.lr_min = float(lr_min)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)
        self.batch_size = int(batch_size)
        self.val_frac = float(val_frac)
        self.patience = int(early_stopping_patience)
        self.device = torch.device(device)
        self.verbose = bool(verbose)
        self.gamma = float(gamma)
        self.mono_weight = float(mono_weight)
        self.monotonicity_direction = monotonicity_direction
        self.ema_decay = float(ema_decay)
        self.mixup_alpha = float(mixup_alpha)
        self.lr_warmup_epochs = int(lr_warmup_epochs)
        self.use_swa = bool(use_swa)
        self.swa_start_frac = float(swa_start_frac)
        self.seed = seed

        if amp is None:
            amp = self.device.type == "cuda"
        self.amp = bool(amp)

        sched_kw = scheduler_kwargs or {}
        self.sched = SparsityScheduler(total_epochs=self.epochs, **sched_kw)

        self.history: dict[str, list[float]] = {
            "train_total": [],
            "train_pred": [],
            "train_recon": [],
            "train_sparsity": [],
            "train_bimodal": [],
            "val_pred": [],
            "n_active_gates": [],
            "phase": [],
            "lr": [],
        }

    # ------------------------------------------------------------------

    def _make_loaders(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        C: np.ndarray | None,
        W: np.ndarray | None,
    ) -> tuple[DataLoader, DataLoader]:
        n = len(X)
        n_val = max(1, int(round(self.val_frac * n)))
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(n)
        val_idx, tr_idx = idx[:n_val], idx[n_val:]

        def _to(arr: np.ndarray | None, idx_: np.ndarray) -> torch.Tensor | None:
            if arr is None:
                return None
            return torch.tensor(arr[idx_], dtype=torch.float32)

        X_tr = _to(X, tr_idx)
        Y_tr = _to(Y, tr_idx)
        X_val = _to(X, val_idx)
        Y_val = _to(Y, val_idx)
        C_tr = _to(C, tr_idx) if C is not None else None
        C_val = _to(C, val_idx) if C is not None else None
        W_tr = _to(W, tr_idx) if W is not None else None

        tr_tensors = [t for t in [X_tr, Y_tr, C_tr, W_tr] if t is not None]
        val_tensors = [t for t in [X_val, Y_val, C_val] if t is not None]

        tr_loader = DataLoader(
            TensorDataset(*tr_tensors),
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False,
        )
        val_loader = DataLoader(
            TensorDataset(*val_tensors),
            batch_size=self.batch_size * 4,
            shuffle=False,
        )
        return tr_loader, val_loader

    # ------------------------------------------------------------------

    def _validation_metric_name(self) -> str:
        return "val_bce" if self.model.pred_head.task == "classification" else "val_mse"

    def _validation_metric_from_tensors(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
    ) -> float:
        preds = preds.reshape(-1)
        targets = targets.reshape(-1)
        if self.model.pred_head.task == "classification":
            probs = preds.clamp(1e-7, 1.0 - 1e-7)
            return float(
                torch.nn.functional.binary_cross_entropy(
                    probs, targets.float(), reduction="mean"
                )
            )
        return float(((preds - targets) ** 2).mean())

    def _evaluate_validation_metric(
        self,
        model: nn.Module,
        val_loader: DataLoader,
        has_C: bool,
    ) -> float:
        model.eval()
        preds, ys = [], []
        with torch.no_grad():
            for vbatch in val_loader:
                Xv = vbatch[0].to(self.device, non_blocking=True)
                Yv = vbatch[1].to(self.device, non_blocking=True)
                Cv = vbatch[2].to(self.device, non_blocking=True) if has_C else None
                yh, _, _ = model(Xv, Cv)
                preds.append(yh.cpu())
                ys.append(Yv.cpu())
        pred_t = torch.cat(preds).reshape(-1)
        y_t = torch.cat(ys).reshape(-1)
        return self._validation_metric_from_tensors(pred_t, y_t)

    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        C: np.ndarray | None = None,
        sample_weights: np.ndarray | None = None,
    ) -> "DeepMixTrainer":
        """Fit the model."""
        self.model.to(self.device)

        tr_loader, val_loader = self._make_loaders(X, Y, C, sample_weights)
        has_C = C is not None
        has_W = sample_weights is not None

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        # Cosine annealing after warmup
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, self.epochs - self.lr_warmup_epochs), eta_min=self.lr_min
        )

        loss_fn = DeepMixLoss(
            task=self.model.pred_head.task,
            gamma=self.gamma,
            mono_weight=self.mono_weight,
            monotonicity_direction=self.monotonicity_direction,
        ).to(self.device)

        # EMA model
        ema_model: nn.Module | None = None
        if self.ema_decay > 0.0:
            ema_model = copy.deepcopy(self.model).to(self.device)
            ema_model.eval()
            for p in ema_model.parameters():
                p.requires_grad_(False)

        # SWA model
        swa_model: nn.Module | None = None
        swa_n = 0
        swa_start = int(self.swa_start_frac * self.epochs) if self.use_swa else self.epochs + 1

        # Mixup RNG
        mixup_seed = 42 if self.seed is None else int(self.seed)
        mixup_rng = np.random.default_rng(mixup_seed) if self.mixup_alpha > 0.0 else None

        # AMP
        use_amp = self.amp and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_val = float("inf")
        best_state: dict | None = None
        no_improve = 0
        prev_phase = 0
        gates_frozen = False

        for epoch in range(self.epochs):
            weights = self.sched.get_weights(epoch)
            loss_fn.alpha = weights["alpha"]
            loss_fn.beta = weights["beta"]
            loss_fn.lambda_ = weights["lambda_"]

            self.model.gate.temperature = weights["temperature"]

            # Gate freezing at Phase 2 → 3 transition
            cur_phase = weights["phase"]
            if cur_phase == 3 and prev_phase == 2 and not gates_frozen:
                n_frozen = self.model.gate.freeze_inactive_gates(threshold=0.5)
                gates_frozen = True
                if self.verbose:
                    n_active = self.model.gate.n_selected()
                    print(
                        f"  [Gate freeze] Froze {n_frozen} gates, "
                        f"{n_active} active remaining"
                    )
                if ema_model is not None:
                    ema_model.load_state_dict(copy.deepcopy(self.model.state_dict()))
                    ema_model.eval()
                    for p_ in ema_model.parameters():
                        p_.requires_grad_(False)
            prev_phase = cur_phase

            # LR warmup
            if epoch < self.lr_warmup_epochs:
                warmup_factor = (epoch + 1) / self.lr_warmup_epochs
                for pg in optimizer.param_groups:
                    pg["lr"] = self.lr * warmup_factor

            self.history["lr"].append(float(optimizer.param_groups[0]["lr"]))

            # --- Train ---
            self.model.train()
            epoch_stats: dict[str, list[float]] = {
                "total": [],
                "pred": [],
                "recon": [],
                "sparsity": [],
                "bimodal": [],
            }

            for batch in tr_loader:
                X_b = batch[0].to(self.device, non_blocking=True)
                Y_b = batch[1].to(self.device, non_blocking=True)
                idx_offset = 2
                C_b: torch.Tensor | None = None
                if has_C:
                    C_b = batch[idx_offset].to(self.device, non_blocking=True)
                    idx_offset += 1
                W_b: torch.Tensor | None = None
                if has_W:
                    W_b = batch[idx_offset].to(self.device, non_blocking=True)

                # Mixup (Phase 1-2 only)
                if (
                    self.mixup_alpha > 0.0
                    and mixup_rng is not None
                    and weights["phase"] < 3
                    and X_b.shape[0] > 1
                ):
                    lam = float(mixup_rng.beta(self.mixup_alpha, self.mixup_alpha))
                    lam = max(lam, 1.0 - lam)  # standard mixup convention
                    perm = torch.randperm(X_b.shape[0], device=X_b.device)
                    X_b = lam * X_b + (1.0 - lam) * X_b[perm]
                    Y_b = lam * Y_b + (1.0 - lam) * Y_b[perm]
                    if C_b is not None:
                        C_b = lam * C_b + (1.0 - lam) * C_b[perm]
                    # Note: sample weights are not mixed up (kept from original)

                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    Y_hat, X_hat, _ = self.model(X_b, C_b)
                    losses = loss_fn(
                        self.model, Y_hat, X_hat, Y_b, X_b,
                        sample_weights=W_b, C=C_b,
                    )

                if use_amp:
                    scaler.scale(losses["total"]).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    losses["total"].backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    optimizer.step()

                if ema_model is not None:
                    _ema_update(ema_model, self.model, self.ema_decay)

                epoch_stats["total"].append(losses["total"].item())
                epoch_stats["pred"].append(losses["prediction"].item())
                epoch_stats["recon"].append(losses["reconstruction"].item())
                epoch_stats["sparsity"].append(losses["sparsity"].item())
                epoch_stats["bimodal"].append(losses["bimodal"].item())

            if epoch >= self.lr_warmup_epochs:
                lr_scheduler.step()

            # SWA accumulation
            if self.use_swa and epoch >= swa_start:
                if swa_model is None:
                    swa_model = copy.deepcopy(self.model).to(self.device)
                    swa_model.eval()
                    for p_ in swa_model.parameters():
                        p_.requires_grad_(False)
                    swa_n = 1
                else:
                    swa_n += 1
                    ssd = swa_model.state_dict()
                    msd = self.model.state_dict()
                    alpha = 1.0 / swa_n
                    for k in ssd:
                        if torch.is_floating_point(ssd[k]):
                            ssd[k].mul_(1.0 - alpha).add_(msd[k].detach(), alpha=alpha)
                        else:
                            ssd[k].copy_(msd[k])
                    swa_model.load_state_dict(ssd)

            # --- Validate ---
            eval_model = ema_model if ema_model is not None else self.model
            task = self.model.pred_head.task
            metric_label = self._validation_metric_name()
            val_metric = self._evaluate_validation_metric(eval_model, val_loader, has_C)

            n_active = self.model.gate.n_selected()

            self.history["train_total"].append(float(np.mean(epoch_stats["total"])))
            self.history["train_pred"].append(float(np.mean(epoch_stats["pred"])))
            self.history["train_recon"].append(float(np.mean(epoch_stats["recon"])))
            self.history["train_sparsity"].append(float(np.mean(epoch_stats["sparsity"])))
            self.history["train_bimodal"].append(float(np.mean(epoch_stats["bimodal"])))
            self.history["val_pred"].append(val_metric)
            self.history["n_active_gates"].append(n_active)
            self.history["phase"].append(weights["phase"])

            if self.verbose and (epoch % 20 == 0 or epoch == self.epochs - 1):
                print(
                    f"Epoch {epoch:4d} | phase={weights['phase']} "
                    f"| train_pred={np.mean(epoch_stats['pred']):.4f} "
                    f"| {metric_label}={val_metric:.4f} "
                    f"| recon={np.mean(epoch_stats['recon']):.4f} "
                    f"| sparsity={np.mean(epoch_stats['sparsity']):.4f} "
                    f"| n_active={n_active}/{self.model.p} "
                    f"| lambda={loss_fn.lambda_:.5f}"
                    f"| temp={weights['temperature']:.3f}"
                )

            # Early stopping on validation metric (task-aware: BCE for
            # classification, MSE for regression).
            if val_metric < best_val - 1e-6:
                best_val = val_metric
                if ema_model is not None:
                    best_state = copy.deepcopy(ema_model.state_dict())
                else:
                    best_state = copy.deepcopy(self.model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    if self.verbose:
                        print(f"Early stopping at epoch {epoch}")
                    break

        # Post-hoc: compare best-val vs SWA vs final, pick best on val
        candidates: list[tuple[str, nn.Module]] = []
        if best_state is not None:
            best_model_clone = copy.deepcopy(self.model)
            best_model_clone.load_state_dict(best_state)
            candidates.append(("best", best_model_clone))
        if swa_model is not None:
            # Update BN stats for SWA if any (none here, but stays safe)
            candidates.append(("swa", swa_model))
        if ema_model is not None:
            candidates.append(("ema", ema_model))

        if candidates:
            metric_label = self._validation_metric_name()
            scored = [
                (name, m, self._evaluate_validation_metric(m, val_loader, has_C))
                for name, m in candidates
            ]
            scored.sort(key=lambda x: x[2])
            winner_name, winner_model, winner_metric = scored[0]
            if self.verbose:
                print(
                    f"  [Model select] winner={winner_name} {metric_label}={winner_metric:.4f}  "
                    f"options={[(n, round(v,4)) for n,_,v in scored]}"
                )
            self.model.load_state_dict(winner_model.state_dict())
            self.best_val_metric = winner_metric
            self.best_model_metric_name = metric_label
            if self.model.pred_head.task == "classification":
                self.best_val_bce = winner_metric
            else:
                self.best_val_mse = winner_metric
            self.best_model_tag = winner_name
        self.model.eval()
        return self


def fit_ensemble(
    model_factory,
    X: np.ndarray,
    Y: np.ndarray,
    C: np.ndarray | None = None,
    sample_weights: np.ndarray | None = None,
    n_members: int = 5,
    seeds: list[int] | None = None,
    trainer_kwargs: dict[str, Any] | None = None,
    lambda_max_targets: list[float] | None = None,
) -> list[DeepMix]:
    """
    Train a deep ensemble of DeepMix models with different seeds.

    Parameters
    ----------
    model_factory : callable() -> DeepMix
        Zero-argument factory returning a fresh untrained model.
    X, Y, C, sample_weights : training arrays
    n_members : int
        Number of ensemble members.
    seeds : list[int] | None
        Per-member seeds; defaults to range(n_members).
    trainer_kwargs : dict
        Kwargs passed to DeepMixTrainer.
    lambda_max_targets : list[float] | None
        Per-member sparsity targets. If given, overrides
        ``trainer_kwargs["scheduler_kwargs"]["lambda_max"]`` for each member.

    Returns
    -------
    list of trained DeepMix models.
    """
    from ..utils.reproducibility import seed_everything

    if seeds is None:
        seeds = list(range(n_members))
    if trainer_kwargs is None:
        trainer_kwargs = {}

    members: list[DeepMix] = []
    for i, s in enumerate(seeds[:n_members]):
        seed_everything(s)
        m = model_factory()
        tk = copy.deepcopy(trainer_kwargs)
        tk.setdefault("verbose", False)
        tk["seed"] = s
        if lambda_max_targets is not None and i < len(lambda_max_targets):
            sched_kw = dict(tk.get("scheduler_kwargs") or {})
            sched_kw["lambda_max"] = float(lambda_max_targets[i])
            tk["scheduler_kwargs"] = sched_kw
        tr = DeepMixTrainer(m, **tk)
        tr.fit(X, Y, C, sample_weights)
        members.append(m)
    return members


@torch.no_grad()
def ensemble_predict(
    models: list[DeepMix],
    X: np.ndarray,
    C: np.ndarray | None = None,
    return_std: bool = False,
    device: str | torch.device = "cpu",
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Average predictions across an ensemble. Optionally return std."""
    device = torch.device(device)
    X_t = torch.tensor(X, dtype=torch.float32, device=device)
    C_t = torch.tensor(C, dtype=torch.float32, device=device) if C is not None else None
    preds = []
    for m in models:
        m.to(device).eval()
        yh, _, _ = m(X_t, C_t)
        preds.append(yh.cpu().numpy().reshape(-1))
    P = np.stack(preds, axis=0)
    mean = P.mean(axis=0)
    if return_std:
        return mean, P.std(axis=0)
    return mean


def ensemble_gates(models: list[DeepMix]) -> np.ndarray:
    """Per-model gate vectors stacked into (n_models, p)."""
    gs = [m.get_gates().detach().cpu().numpy().reshape(-1) for m in models]
    return np.stack(gs, axis=0)
