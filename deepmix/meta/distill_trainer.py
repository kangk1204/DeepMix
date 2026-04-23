"""
Meta-distillation trainer.

Pretrain DeepMix's shared exposure bank + interaction encoder + prediction
head on a distribution of synthetic tasks, using TabPFN's in-context
predictions as the teacher signal.

Loss: Gaussian NLL matching against the teacher mean/std. The student
model is run in "shared" mode so it can handle the variable ``p`` across
tasks without re-instantiation.
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

from ..model.deepmix import DeepMix
from ..utils.reproducibility import seed_everything
from .tabpfn_teacher import TabPFNTeacher
from .task_sampler import SyntheticTaskSampler, Task


class MetaDistillTrainer:
    """
    Trains DeepMix in shared-exposure mode to match TabPFN's in-context
    predictions on synthetic tasks.

    Parameters
    ----------
    model : DeepMix
        Must be constructed with ``exposure_mode='shared'``. Its ``p`` will
        change per task (the shared bank handles variable ``p``).
    teacher : TabPFNTeacher
    sampler : SyntheticTaskSampler
    lr : float
        Outer-loop learning rate for AdamW.
    inner_steps : int
        First-order MAML inner steps per task (set 0 to disable inner loop).
    inner_lr : float
        Inner-loop learning rate.
    device : str
    freeze_gate : bool
        If True, freeze the gate module during meta-pretraining so its
        semantics (L0 + bimodality) are preserved for fine-tune.
    amp : bool
        Enable autocast + GradScaler on CUDA.
    """

    def __init__(
        self,
        model: DeepMix,
        teacher: TabPFNTeacher,
        sampler: SyntheticTaskSampler,
        lr: float = 3e-4,
        weight_decay: float = 1e-5,
        inner_steps: int = 0,
        inner_lr: float = 1e-2,
        device: str | None = None,
        freeze_gate: bool = True,
        amp: bool | None = None,
        grad_clip: float = 1.0,
    ) -> None:
        if model.exposure_mode != "shared":
            raise ValueError(
                "MetaDistillTrainer requires the model to be constructed with "
                "exposure_mode='shared'"
            )
        self.model = model
        self.teacher = teacher
        self.sampler = sampler
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.inner_steps = int(inner_steps)
        self.inner_lr = float(inner_lr)
        self.grad_clip = float(grad_clip)
        self.freeze_gate = bool(freeze_gate)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model.to(self.device)

        if self.freeze_gate:
            for p in self.model.gate.parameters():
                p.requires_grad_(False)

        self.optim_params = [
            p for n, p in self.model.named_parameters()
            if p.requires_grad
        ]
        self.optimizer = torch.optim.AdamW(
            self.optim_params, lr=self.lr, weight_decay=self.weight_decay
        )

        if amp is None:
            amp = self.device.type == "cuda"
        self.amp = bool(amp)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)

        self.history: list[dict] = []

    # ------------------------------------------------------------------

    @staticmethod
    def _gaussian_nll(
        mu_s: torch.Tensor, mu_t: torch.Tensor, sigma_t: torch.Tensor
    ) -> torch.Tensor:
        """NLL of student mean under teacher Gaussian(mu_t, sigma_t).

        Equivalent up to constant to 0.5 * ((mu_s - mu_t) / sigma_t)^2 + log sigma_t.
        """
        sigma_t = sigma_t.clamp(min=1e-3)
        return (
            0.5 * ((mu_s - mu_t) / sigma_t) ** 2 + torch.log(sigma_t)
        ).mean()

    # ------------------------------------------------------------------

    def _forward_on_task(self, task: Task) -> torch.Tensor:
        """Run DeepMix on task query, returns predicted mean (n_qry,)."""
        X_qry = torch.as_tensor(task.X_qry, dtype=torch.float32, device=self.device)
        # Covariates: task samples don't have distinct C; use zeros.
        C_qry = torch.zeros(X_qry.shape[0], max(self.model.q, 0), device=self.device)
        feature_ids = torch.arange(task.meta["p"], device=self.device)
        self.model.p = task.meta["p"]  # inform downstream modules
        y_hat, _, _ = self.model(X_qry, C_qry if self.model.q > 0 else None, feature_ids=feature_ids)
        return y_hat.reshape(-1)

    # ------------------------------------------------------------------

    def train_step(self, task: Task) -> float:
        """Single outer step on one task. Returns the loss value."""
        # Teacher forward (cached if available)
        t = self.teacher.teach(task)
        mu_t = torch.as_tensor(t["mean"], dtype=torch.float32, device=self.device)
        sigma_t = torch.as_tensor(t["std"], dtype=torch.float32, device=self.device)

        self.optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=self.amp):
            mu_s = self._forward_on_task(task)
            loss = self._gaussian_nll(mu_s, mu_t, sigma_t)
        if self.amp:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.optim_params, self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(self.optim_params, self.grad_clip)
            self.optimizer.step()
        return float(loss.detach().cpu())

    # ------------------------------------------------------------------

    def pretrain(
        self,
        n_tasks: int,
        start_task_id: int = 0,
        log_every: int = 50,
        checkpoint_path: str | Path | None = None,
        progress: bool = True,
    ) -> None:
        """Train for ``n_tasks`` outer steps (one task per step)."""
        self.model.train()
        t0 = time.time()
        ema_loss: float | None = None
        losses: list[float] = []
        last_save = t0

        for i in range(n_tasks):
            task = self.sampler.sample_one(task_id=start_task_id + i)
            try:
                loss = self.train_step(task)
            except Exception as e:
                # If TabPFN / teacher fails on this task, skip it gracefully.
                if progress:
                    print(f"  [skip task {i}] {type(e).__name__}: {str(e)[:80]}")
                continue
            losses.append(loss)
            ema_loss = loss if ema_loss is None else 0.98 * ema_loss + 0.02 * loss
            self.history.append({
                "step": i,
                "task_id": start_task_id + i,
                "p": task.meta["p"],
                "family": task.meta["family"],
                "loss": loss,
                "ema_loss": ema_loss,
            })

            if progress and (i % log_every == 0 or i == n_tasks - 1):
                dt = time.time() - t0
                rate = (i + 1) / max(dt, 1e-6)
                print(
                    f"[{i+1}/{n_tasks}] family={task.meta['family']:<15} "
                    f"p={task.meta['p']:<3} "
                    f"loss={loss:+.4f} ema={ema_loss:+.4f} "
                    f"rate={rate:.1f} tasks/s"
                )

            # Periodic checkpoint
            if (
                checkpoint_path is not None
                and (time.time() - last_save) > 10 * 60
            ):
                self.save_checkpoint(checkpoint_path)
                last_save = time.time()

        if checkpoint_path is not None:
            self.save_checkpoint(checkpoint_path)

    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.model.state_dict(),
            "exposure_mode": self.model.exposure_mode,
            "d_embed": self.model.d_embed,
            "p_max": getattr(self.model.exposure_bank, "p_max", None),
            "feature_id_dim": getattr(self.model.exposure_bank, "feature_id_dim", None),
            "history_tail": self.history[-200:],
        }
        torch.save(payload, path)
        print(f"  [checkpoint] saved to {path}")

    @staticmethod
    def load_into(
        model: DeepMix, path: str | Path, strict: bool = False
    ) -> dict:
        """Load a prior checkpoint into ``model``. Returns the payload dict."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = payload["state_dict"]
        missing, unexpected = model.load_state_dict(state, strict=strict)
        return {"missing": missing, "unexpected": unexpected, "payload": payload}
