"""
SparsityScheduler: 3-phase annealing of (alpha, beta, lambda, temperature) weights.

Phase 1 — Warm-up (first warmup_frac of epochs):
  lambda = 0, beta = beta_init, alpha = alpha, temperature = temp_init
  Goal: Let all gates explore; learn good representations

Phase 2 — Gate Selection (middle select_frac of epochs):
  lambda: linearly anneals from 0 → lambda_max
  beta: linearly anneals from beta_init → beta_final
  temperature: linearly anneals from temp_init → temp_final
  alpha = alpha
  Goal: Gradually close unimportant gates

Phase 3 — Fine-tuning (remaining epochs):
  lambda = lambda_max (fixed)
  beta = beta_final
  temperature = temp_final
  alpha = alpha
  Goal: Refine predictions with selected feature subset
"""

from __future__ import annotations

import math


class SparsityScheduler:
    """
    Manages 3-phase loss weight annealing.

    Parameters
    ----------
    total_epochs : int
    warmup_frac : float
        Fraction of epochs for warm-up phase (default 0.2).
    select_frac : float
        Fraction of epochs for gate-selection phase (default 0.6).
    alpha : float
        Prediction loss weight (constant, default 1.0).
    beta_init : float
        Initial reconstruction weight (default 0.3 during warmup).
    beta_final : float
        Final reconstruction weight (default 0.1 during fine-tune).
    lambda_max : float
        Maximum sparsity penalty (default 0.01).
    temp_init : float
        Initial gate temperature (default 1.0, soft gates).
    temp_final : float
        Final gate temperature (default 0.1, hard gates).
    """

    def __init__(
        self,
        total_epochs: int,
        warmup_frac: float = 0.2,
        select_frac: float = 0.6,
        alpha: float = 1.0,
        beta_init: float = 0.3,
        beta_final: float = 0.1,
        lambda_max: float = 0.01,
        temp_init: float = 1.0,
        temp_final: float = 0.1,
    ) -> None:
        self.total_epochs = int(total_epochs)
        self.warmup_end = int(math.floor(warmup_frac * self.total_epochs))
        self.select_end = int(math.floor((warmup_frac + select_frac) * self.total_epochs))

        self.alpha = float(alpha)
        self.beta_init = float(beta_init)
        self.beta_final = float(beta_final)
        self.lambda_max = float(lambda_max)
        self.temp_init = float(temp_init)
        self.temp_final = float(temp_final)

    def get_weights(self, epoch: int) -> dict[str, float]:
        """
        Return (alpha, beta, lambda_, temperature) for given epoch (0-indexed).
        """
        if epoch < self.warmup_end:
            # Phase 1: warm-up
            return {
                "alpha": self.alpha,
                "beta": self.beta_init,
                "lambda_": 0.0,
                "temperature": self.temp_init,
                "phase": 1,
            }
        elif epoch < self.select_end:
            # Phase 2: gate selection — linear annealing
            t = (epoch - self.warmup_end) / max(1, self.select_end - self.warmup_end)
            lam = t * self.lambda_max
            beta = self.beta_init + t * (self.beta_final - self.beta_init)
            temp = self.temp_init + t * (self.temp_final - self.temp_init)
            return {
                "alpha": self.alpha,
                "beta": float(beta),
                "lambda_": float(lam),
                "temperature": float(temp),
                "phase": 2,
            }
        else:
            # Phase 3: fine-tuning
            return {
                "alpha": self.alpha,
                "beta": self.beta_final,
                "lambda_": self.lambda_max,
                "temperature": self.temp_final,
                "phase": 3,
            }
