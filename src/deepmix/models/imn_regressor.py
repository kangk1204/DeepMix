from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ModuleNotFoundError as e:  # pragma: no cover
    raise ModuleNotFoundError(
        "deepmix.models requires PyTorch. Create a venv and `pip install torch`."
    ) from e

from .exposure_subnet import ExposureSubnet
from .interaction_module import InteractionModule


class DeepMixRegressor(nn.Module):
    """
    Minimal Interpretable Mixture Network (IMN) for continuous outcomes.

    - Per-exposure subnet phi_i(x_i)
    - Sum aggregation
    - Optional pairwise interaction module
    - Optional linear confounder adjustment
    """

    def __init__(
        self,
        p: int,
        k: int = 0,
        hidden_dim: int = 32,
        exposure_dropout: float = 0.0,
        *,
        interactions: bool = False,
        interaction_embed_dim: int = 16,
        interaction_pair_hidden_dim: int = 32,
    ):
        super().__init__()
        if p <= 0:
            raise ValueError("p must be positive")
        if k < 0:
            raise ValueError("k must be >= 0")

        self.p = int(p)
        self.k = int(k)
        self.exposure_dropout = float(exposure_dropout)
        self.exposure_nets = nn.ModuleList(
            [ExposureSubnet(hidden_dim=hidden_dim, dropout=self.exposure_dropout) for _ in range(self.p)]
        )
        self.interaction_module = (
            InteractionModule(
                p=self.p,
                embed_dim=int(interaction_embed_dim),
                pair_hidden_dim=int(interaction_pair_hidden_dim),
                symmetric_psi=True,
            )
            if interactions and self.p >= 2
            else None
        )
        self.confounder_linear = nn.Linear(self.k, 1, bias=False) if self.k else None
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        X: torch.Tensor,
        C: torch.Tensor | None = None,
        anchor_prior: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # X: (batch, p)
        if X.ndim != 2 or X.shape[1] != self.p:
            raise ValueError(f"X must have shape (batch, {self.p}), got {tuple(X.shape)}")
        y = torch.zeros((X.shape[0],), device=X.device, dtype=X.dtype)
        for j, net in enumerate(self.exposure_nets):
            y = y + net(X[:, j : j + 1]).squeeze(-1)

        if self.interaction_module is not None:
            y = y + self.interaction_module(X)

        if self.confounder_linear is not None:
            if C is None:
                raise ValueError("Model expects confounders C but got None")
            if C.ndim != 2 or C.shape[1] != self.k:
                raise ValueError(f"C must have shape (batch, {self.k}), got {tuple(C.shape)}")
            y = y + self.confounder_linear(C).squeeze(-1)
        return (y + self.bias).reshape(-1)  # (batch,)

    @torch.no_grad()
    def predict(self, X: np.ndarray, C: np.ndarray | None, device: str) -> np.ndarray:
        self.eval()
        device = _resolve_device(device)
        X_t = torch.as_tensor(np.asarray(X, dtype=np.float32), device=device)
        C_t = None if C is None else torch.as_tensor(np.asarray(C, dtype=np.float32), device=device)
        y = self.forward(X_t, C_t, None).detach().cpu().numpy()
        return y


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 200
    lr: float = 1e-3
    batch_size: int = 256
    weight_decay: float = 0.0
    seed: int = 0
    device: str = "cpu"
    ema_decay: float = 0.0


def _resolve_device(device: str) -> str:
    device = (device or "auto").strip().lower()
    cuda_ok = bool(torch.cuda.is_available())
    mps_ok = bool(torch.backends.mps.is_available() and torch.backends.mps.is_built())
    if device == "auto":
        if cuda_ok:
            return "cuda"
        if mps_ok:
            return "mps"
        return "cpu"
    if device == "mps":
        if mps_ok:
            return "mps"
        return "cpu"
    if device.startswith("cuda"):
        if cuda_ok:
            return device
        return "cpu"
    if device == "cpu":
        return "cpu"
    return device


def _weighted_mse_torch(
    pred: torch.Tensor,
    y: torch.Tensor,
    w: torch.Tensor | None,
) -> torch.Tensor:
    err2 = (pred - y) ** 2
    if w is None:
        return err2.mean()
    ww = torch.clamp(w, min=1e-12)
    return (err2 * ww).sum() / ww.sum()


@torch.no_grad()
def _ema_update(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    if float(decay) <= 0.0 or float(decay) >= 1.0:
        return
    msd = model.state_dict()
    esd = ema_model.state_dict()
    for k, mv in msd.items():
        ev = esd[k]
        if torch.is_floating_point(ev):
            ev.mul_(float(decay)).add_(mv.detach(), alpha=(1.0 - float(decay)))
        else:
            ev.copy_(mv)


def train_deepmix(
    model: DeepMixRegressor,
    *,
    X_train: np.ndarray,
    C_train: np.ndarray | None,
    y_train: np.ndarray,
    cfg: TrainConfig,
    anchor_prior_train: np.ndarray | None = None,
    verbose: bool = False,
) -> list[dict[str, float]]:
    device = _resolve_device(cfg.device)
    torch.manual_seed(int(cfg.seed))

    model.to(device)
    model.train()

    X_t = torch.as_tensor(np.asarray(X_train, dtype=np.float32))
    y_t = torch.as_tensor(np.asarray(y_train, dtype=np.float32).reshape(-1))
    a_t = None
    if anchor_prior_train is not None:
        a_t = torch.as_tensor(np.asarray(anchor_prior_train, dtype=np.float32).reshape(-1))

    ds_tensors: list[torch.Tensor] = [X_t]
    if model.k:
        if C_train is None:
            raise ValueError("C_train is required when model.k > 0")
        C_t = torch.as_tensor(np.asarray(C_train, dtype=np.float32))
        ds_tensors.append(C_t)
    ds_tensors.append(y_t)
    if a_t is not None:
        ds_tensors.append(a_t)
    ds = TensorDataset(*ds_tensors)

    dl = DataLoader(ds, batch_size=int(cfg.batch_size), shuffle=True, drop_last=False)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))
    loss_fn = nn.MSELoss()

    history: list[dict[str, float]] = []
    for epoch in range(int(cfg.epochs)):
        total = 0.0
        n_seen = 0
        for batch in dl:
            opt.zero_grad(set_to_none=True)
            idx = 0
            xb = batch[idx]
            idx += 1
            cb = None
            if model.k:
                cb = batch[idx]
                idx += 1
            yb = batch[idx]
            idx += 1
            ab = None
            if a_t is not None:
                ab = batch[idx]
                idx += 1

            xb = xb.to(device)
            yb = yb.to(device)
            if cb is not None:
                cb = cb.to(device)
            if ab is not None:
                ab = ab.to(device)
            pred = model(xb, cb, ab)

            base_loss = loss_fn(pred, yb)
            loss = base_loss
            if hasattr(model, "auxiliary_loss"):
                aux = model.auxiliary_loss(xb, cb if model.k else None, anchor_prior=ab)
                if aux is not None:
                    loss = loss + aux
            loss.backward()
            opt.step()
            total += float(base_loss.detach().cpu().item()) * int(yb.shape[0])
            n_seen += int(yb.shape[0])

        mse = total / max(1, n_seen)
        history.append({"epoch": float(epoch + 1), "mse_train": float(mse)})
        if verbose and ((epoch + 1) % 50 == 0 or epoch == 0):
            print(f"[deepmix] epoch {epoch+1:4d}/{cfg.epochs} mse_train={mse:.6f} device={device}")
    return history


@torch.no_grad()
def _eval_mse(
    model: DeepMixRegressor,
    *,
    X: np.ndarray,
    C: np.ndarray | None,
    anchor_prior: np.ndarray | None,
    y: np.ndarray,
    sample_weight: np.ndarray | None,
    device: str,
) -> float:
    model.eval()
    X_t = torch.as_tensor(np.asarray(X, dtype=np.float32), device=device)
    y_t = torch.as_tensor(np.asarray(y, dtype=np.float32).reshape(-1), device=device)
    C_t = None if C is None else torch.as_tensor(np.asarray(C, dtype=np.float32), device=device)
    A_t = (
        None
        if anchor_prior is None
        else torch.as_tensor(np.asarray(anchor_prior, dtype=np.float32).reshape(-1), device=device)
    )
    w_t = None
    if sample_weight is not None:
        w_t = torch.as_tensor(np.asarray(sample_weight, dtype=np.float32).reshape(-1), device=device)
    pred = model(X_t, C_t, A_t)
    return float(_weighted_mse_torch(pred, y_t, w_t).detach().cpu().item())


def train_deepmix_early_stopping(
    model: DeepMixRegressor,
    *,
    X_train: np.ndarray,
    C_train: np.ndarray | None,
    y_train: np.ndarray,
    X_val: np.ndarray | None,
    C_val: np.ndarray | None,
    y_val: np.ndarray | None,
    sample_weight_train: np.ndarray | None,
    sample_weight_val: np.ndarray | None,
    cfg: TrainConfig,
    anchor_prior_train: np.ndarray | None = None,
    anchor_prior_val: np.ndarray | None = None,
    patience: int = 30,
    min_delta: float = 0.0,
    verbose: bool = False,
) -> dict[str, object]:
    """
    Train DeepMix with optional validation-based early stopping.
    """
    device = _resolve_device(cfg.device)
    torch.manual_seed(int(cfg.seed))
    if float(cfg.ema_decay) < 0.0 or float(cfg.ema_decay) >= 1.0:
        raise ValueError("cfg.ema_decay must be in [0, 1)")

    model.to(device)
    model.train()
    use_ema = float(cfg.ema_decay) > 0.0
    ema_model: nn.Module | None = None
    if use_ema:
        ema_model = copy.deepcopy(model).to(device)
        ema_model.eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    X_t = torch.as_tensor(np.asarray(X_train, dtype=np.float32))
    y_t = torch.as_tensor(np.asarray(y_train, dtype=np.float32).reshape(-1))
    w_t = None if sample_weight_train is None else torch.as_tensor(np.asarray(sample_weight_train, dtype=np.float32).reshape(-1))
    a_t = None
    if anchor_prior_train is not None:
        a_t = torch.as_tensor(np.asarray(anchor_prior_train, dtype=np.float32).reshape(-1))

    ds_tensors: list[torch.Tensor] = [X_t]
    if model.k:
        if C_train is None:
            raise ValueError("C_train is required when model.k > 0")
        C_t = torch.as_tensor(np.asarray(C_train, dtype=np.float32))
        ds_tensors.append(C_t)
    ds_tensors.append(y_t)
    if w_t is not None:
        ds_tensors.append(w_t)
    if a_t is not None:
        ds_tensors.append(a_t)
    ds = TensorDataset(*ds_tensors)

    dl = DataLoader(ds, batch_size=int(cfg.batch_size), shuffle=True, drop_last=False)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))

    use_val = X_val is not None and y_val is not None
    best_metric = float("inf")
    best_epoch = 0
    wait = 0
    best_source = "model"
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    history: list[dict[str, float]] = []
    for epoch in range(int(cfg.epochs)):
        model.train()
        total = 0.0
        n_seen = 0

        for batch in dl:
            opt.zero_grad(set_to_none=True)
            idx = 0
            xb = batch[idx]
            idx += 1
            cb = None
            if model.k:
                cb = batch[idx]
                idx += 1
            yb = batch[idx]
            idx += 1
            wb = None
            if w_t is not None:
                wb = batch[idx]
                idx += 1
            ab = None
            if a_t is not None:
                ab = batch[idx]
                idx += 1

            xb = xb.to(device)
            yb = yb.to(device)
            if cb is not None:
                cb = cb.to(device)
            if wb is not None:
                wb = wb.to(device)
            if ab is not None:
                ab = ab.to(device)
            pred = model(xb, cb, ab)

            base_loss = _weighted_mse_torch(pred, yb, wb)
            loss = base_loss
            if hasattr(model, "auxiliary_loss"):
                aux = model.auxiliary_loss(xb, cb if model.k else None, anchor_prior=ab)
                if aux is not None:
                    loss = loss + aux
            loss.backward()
            opt.step()
            if use_ema and ema_model is not None:
                _ema_update(ema_model, model, float(cfg.ema_decay))

            total += float(base_loss.detach().cpu().item()) * int(yb.shape[0])
            n_seen += int(yb.shape[0])

        mse_train = total / max(1, n_seen)

        if use_val:
            eval_model = ema_model if (use_ema and ema_model is not None) else model
            mse_val = _eval_mse(
                eval_model,
                X=X_val,
                C=C_val,
                anchor_prior=anchor_prior_val,
                y=y_val,
                sample_weight=sample_weight_val,
                device=device,
            )
            metric = mse_val
        else:
            mse_val = float("nan")
            metric = mse_train

        history.append(
            {
                "epoch": float(epoch + 1),
                "mse_train": float(mse_train),
                "mse_val": float(mse_val),
            }
        )

        improved = metric < (best_metric - float(min_delta))
        if improved:
            best_metric = float(metric)
            best_epoch = int(epoch + 1)
            wait = 0
            if use_ema and ema_model is not None:
                best_source = "ema"
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            else:
                best_source = "model"
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1

        if verbose and ((epoch + 1) % 25 == 0 or epoch == 0):
            if use_val:
                print(
                    f"[deepmix] epoch {epoch+1:4d}/{cfg.epochs} "
                    f"mse_train={mse_train:.6f} mse_val={mse_val:.6f} "
                    f"best={best_metric:.6f} (ep {best_epoch})"
                )
            else:
                print(f"[deepmix] epoch {epoch+1:4d}/{cfg.epochs} mse_train={mse_train:.6f} (no val)")

        if use_val and wait >= int(patience):
            break

    model.load_state_dict(best_state)
    return {
        "history": history,
        "best_epoch": int(best_epoch),
        "best_metric": float(best_metric),
        "stopped_epoch": int(len(history)),
        "device": device,
        "ema_enabled": bool(use_ema),
        "ema_decay": float(cfg.ema_decay),
        "best_source": str(best_source),
    }


def grad_weights(
    model: DeepMixRegressor,
    *,
    X: np.ndarray,
    C: np.ndarray | None,
    device: str,
    clamp_positive: bool = True,
) -> np.ndarray:
    """
    Gradient-based local weights: mean(dy/dx_i) over the given batch.

    This is primarily for early POCs. For linear additive ground truth, it recovers betas well.
    """
    device = _resolve_device(device)
    model.to(device)
    model.eval()

    X_t = torch.as_tensor(np.asarray(X, dtype=np.float32), device=device)
    X_t.requires_grad_(True)
    if model.k:
        if C is None:
            raise ValueError("C is required when model.k > 0")
        C_t = torch.as_tensor(np.asarray(C, dtype=np.float32), device=device)
        y = model(X_t, C_t)
    else:
        y = model(X_t, None)

    grads = torch.autograd.grad(y.sum(), X_t, retain_graph=False, create_graph=False)[0]  # (n, p)
    g = grads.mean(dim=0)
    if clamp_positive:
        g = torch.clamp(g, min=0.0)
    g_np = g.detach().cpu().numpy().astype(float)
    s = float(g_np.sum())
    if s <= 0:
        return np.zeros_like(g_np)
    return g_np / s
