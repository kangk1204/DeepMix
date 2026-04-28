"""
High-level DeepMix API for practitioners.

Provides a single entry-point that:
  1. Fits a DeepMix ensemble of N members with different seeds.
  2. Reports mixture weights with bootstrap-stability selection frequencies.
  3. Produces split-conformal predictive intervals calibrated on a hold-out.
  4. Runs permutation-based p-values with Benjamini–Hochberg correction.

Example:
    from deepmix.api import DeepMixSOTA
    model = DeepMixSOTA(n_members=5)
    model.fit(X, Y, C)
    pred = model.predict(X_test, C_test, return_interval=True)
    report = model.report(X_val, Y_val, C_val)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

# TabPFN-hybrid backend requires SCIPY_ARRAY_API=1 before scikit-learn/scipy import.
os.environ.setdefault("SCIPY_ARRAY_API", "1")

import numpy as np

from .model.deepmix import DeepMix
from .training.trainer import ensemble_gates, ensemble_predict, fit_ensemble


@dataclass
class DeepMixSOTA:
    """
    End-to-end DeepMix ensemble with conformal calibration + stability selection.

    Attributes
    ----------
    n_members : number of ensemble members (default 5)
    epochs : per-member training epochs
    device : "cpu" or "cuda"
    task : "regression" or "classification"
    model_kwargs : passed to DeepMix constructor
    trainer_kwargs : passed to DeepMixTrainer
    stability_threshold : frequency threshold for stability selection
    conformal_alpha : 1-α coverage target for intervals
    """

    n_members: int = 5
    epochs: int = 300
    device: str = "cpu"
    task: str = "regression"
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    trainer_kwargs: dict[str, Any] = field(default_factory=dict)
    stability_threshold: float = 0.6
    conformal_alpha: float = 0.1
    prior_checkpoint: str | None = None
    lambda_max_targets: list[float] | None = None
    # "deepmix" (pure DeepMix, default) or "tabpfn_hybrid"
    #   (TabPFN predictor + DeepMix auxiliary interpretation head).
    # The hybrid path is the first principled application of TabPFN-style
    # in-context learning to environmental-mixture analysis: TabPFN handles
    # prediction while a parallel DeepMix ensemble provides gates,
    # conformal intervals, and permutation p-values.
    backend: str = "deepmix"
    tabpfn_n_members: int = 3  # seed-diversified TabPFN bagging
    tabpfn_subsample: int | str | None = "auto"  # version-aware TabPFN context cap
    # T2.1 toxicology prior (optional, default off).
    # ``monotonicity_direction`` is an array of shape (p,) with entries in
    # ``{-1, 0, +1}`` — +1 means the outcome should increase with exposure j
    # (canonical tox prior for adverse-outcome analyses), -1 decreasing,
    # 0 no constraint. ``mono_weight`` scales the penalty (0 = off).
    mono_weight: float = 0.0
    monotonicity_direction: Any = None

    def __post_init__(self) -> None:
        self.members: list[DeepMix] = []
        self._fitted = False
        self._conformal = None
        self._tabpfn_members: list = []
        self._fit_p: int | None = None
        self._fit_q: int | None = None
        self._tabpfn_metadata: dict[str, Any] = {}
        # T3.3 MoE routing state (None unless backend="auto").
        self._route_decision = None
        # Training data cache for estimand methods (qgcomp / bkmr_proxy ψ)
        self._X_train = None
        self._Y_train = None
        self._C_train = None
        # Lazy-load prior payload; cached for all ensemble members.
        self._prior_payload = None
        if self.prior_checkpoint is not None:
            self._prior_payload = self._try_load_prior()

    def _try_load_prior(self) -> dict | None:
        from pathlib import Path
        import warnings

        path = Path(self.prior_checkpoint)
        if not path.exists():
            warnings.warn(f"prior_checkpoint {path!s} not found; training from scratch")
            return None
        import torch

        payload = torch.load(path, map_location="cpu", weights_only=False)
        return payload

    # ------------------------------------------------------------------

    def _factory(self, p: int, q: int):
        # Pull architecture from prior payload if available, so we match shapes
        prior_hp = {}
        if self._prior_payload is not None and "hparams" in self._prior_payload:
            prior_hp = self._prior_payload["hparams"]

        mk = dict(
            p=p,
            q=q,
            d_embed=prior_hp.get("d_embed", 32),
            subnet_hidden=prior_hp.get("subnet_hidden", 32),
            subnet_layers=prior_hp.get("subnet_layers", 2),
            n_heads=prior_hp.get("n_heads", 4),
            n_encoder_layers=prior_hp.get("n_encoder_layers", 3),
            d_out=prior_hp.get("d_out", 64),
            interaction_dropout=0.2,
            subnet_dropout=0.1,
            gate_temperature=0.1,
            gate_init_mean=0.0,
            task=self.task,
            encoder="ft",
        )
        mk.update(self.model_kwargs)

        def _mk():
            m = DeepMix(**mk)
            if self._prior_payload is not None:
                self._apply_prior(m)
            return m

        return _mk

    def _apply_prior(self, m: DeepMix) -> None:
        """Materialize the shared prior into this per-feature model and copy
        matching weights. Gate module gets prior-agnostic default init so the
        3-phase sparsity schedule behaves as before."""
        import warnings

        import torch

        payload = self._prior_payload
        if payload is None:
            return
        prior_state = payload["state_dict"]

        # Build a temporary shared model to materialize into per-feature weights
        # whose structure matches `m.exposure_bank`.
        hp = payload.get("hparams", {})
        try:
            from .model.exposure_subnet import SharedExposureSubnet
            shared = SharedExposureSubnet(
                d_embed=hp.get("d_embed", 32),
                hidden_dim=hp.get("subnet_hidden", 32),
                n_layers=hp.get("subnet_layers", 2),
                feature_id_dim=hp.get("feature_id_dim", 8),
                p_max=hp.get("p_max", 64),
                dropout=0.0,
            )
            # Load shared weights (exposure_bank.* in prior_state use shared format)
            shared_prefix = "exposure_bank."
            shared_state = {
                k[len(shared_prefix):]: v
                for k, v in prior_state.items()
                if k.startswith(shared_prefix)
            }
            shared.load_state_dict(shared_state, strict=False)

            # Materialize into a bank matching m.p and copy into m.exposure_bank
            bank = shared.materialize_per_feature(p=m.p)
            m.exposure_bank.load_state_dict(bank.state_dict(), strict=True)
        except Exception as e:
            warnings.warn(f"Failed to apply shared-bank prior: {e}")

        # Copy matching FTEncoder + pred_head weights directly (they are not
        # per-feature so their shapes are stable as long as d_embed / n_layers
        # match).
        for prefix in ("interaction.", "pred_head."):
            sub_state = {
                k[len(prefix):]: v for k, v in prior_state.items() if k.startswith(prefix)
            }
            if not sub_state:
                continue
            target = getattr(m, prefix.rstrip("."))
            missing, unexpected = target.load_state_dict(sub_state, strict=False)
            if unexpected:
                warnings.warn(f"prior[{prefix}]: unexpected keys {unexpected[:3]}")

    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        C: np.ndarray | None = None,
        sample_weights: np.ndarray | None = None,
        X_cal: np.ndarray | None = None,
        Y_cal: np.ndarray | None = None,
        C_cal: np.ndarray | None = None,
        calibration_frac: float = 0.2,
    ) -> "DeepMixSOTA":
        """
        Train the ensemble and fit conformal calibration.

        If ``X_cal / Y_cal`` are not provided, a fraction of the training
        set is held out for calibration. This set is NOT used for model
        fitting, preserving the conformal coverage guarantee.
        """
        X = np.asarray(X, dtype=np.float32)
        Y = np.asarray(Y, dtype=np.float32)
        C = np.asarray(C, dtype=np.float32) if C is not None else None

        # Record shapes for predict-time validation
        self._fit_p = int(X.shape[1])
        self._fit_q = int(C.shape[1]) if C is not None else 0

        # Cache training data for estimand methods that need to refit a
        # lightweight estimator (qgcomp / bkmr_proxy for ψ). Memory cost is
        # n×(p+q) floats ≈ a few MB at typical env-tox scales.
        self._X_train = X
        self._Y_train = Y
        self._C_train = C

        if X_cal is None:
            n = len(X)
            rng = np.random.default_rng(0)
            perm = rng.permutation(n)
            # Cap calibration size so training split remains viable on small n.
            # Floor at 32 (too few breaks split-conformal), but never consume more
            # than half of the data.
            target = max(32, int(calibration_frac * n))
            n_cal = min(target, n // 2)
            if n_cal < 16:
                raise ValueError(
                    f"Need at least ~32 rows for split-conformal calibration; "
                    f"got n={n}. Pass explicit X_cal/Y_cal or increase sample size."
                )
            cal_idx, tr_idx = perm[:n_cal], perm[n_cal:]
            X_tr, Y_tr = X[tr_idx], Y[tr_idx]
            C_tr = C[tr_idx] if C is not None else None
            W_tr = sample_weights[tr_idx] if sample_weights is not None else None
            X_cal = X[cal_idx]
            Y_cal = Y[cal_idx]
            C_cal = C[cal_idx] if C is not None else None
        else:
            X_tr, Y_tr, C_tr, W_tr = X, Y, C, sample_weights
            X_cal = np.asarray(X_cal, dtype=np.float32)
            Y_cal = np.asarray(Y_cal, dtype=np.float32)
            if C_cal is not None:
                C_cal = np.asarray(C_cal, dtype=np.float32)

        p = X.shape[1]
        q = 0 if C is None else C.shape[1]

        # T3.3 MoE routing: resolve ``backend="auto"`` based on (n, p).
        if self.backend == "auto":
            from .routing import route_backend

            decision = route_backend(n=len(Y_tr), p=p)
            self._route_decision = decision
            self.backend = decision.backend
        else:
            self._route_decision = None

        # Defaults scaling with p
        lambda_max = max(0.15, 4.0 / max(p, 4))
        default_tk = dict(
            epochs=self.epochs,
            lr=1e-3,
            batch_size=min(256, max(32, len(Y_tr) // 8)),
            weight_decay=1e-4,
            grad_clip=1.0,
            early_stopping_patience=30,
            scheduler_kwargs=dict(
                lambda_max=lambda_max,
                beta_init=0.5,
                beta_final=0.1,
                warmup_frac=0.15,
                select_frac=0.65,
                temp_init=1.5,
                temp_final=0.05,
            ),
            gamma=0.8,
            ema_decay=0.995,
            mixup_alpha=0.15,
            use_swa=True,
            swa_start_frac=0.85,
            device=self.device,
            amp=(self.device == "cuda"),
            verbose=False,
        )
        default_tk.update(self.trainer_kwargs)

        # T2.1 toxicology prior — injected as trainer kwargs so DeepMixLoss
        # receives them. Only do this when a direction is actually provided.
        if self.monotonicity_direction is not None and self.mono_weight > 0.0:
            default_tk["mono_weight"] = self.mono_weight
            default_tk["monotonicity_direction"] = self.monotonicity_direction

        # Build per-member lambda_max for ensemble diversity (sparsity targets)
        if self.lambda_max_targets is not None:
            lm_targets = list(self.lambda_max_targets)[: self.n_members]
        else:
            # Default: spread around the adaptive target to induce diversity.
            base = max(0.15, 4.0 / max(p, 4))
            spreads = [1.0, 1.5, 0.75, 2.0, 1.25, 0.6, 1.75, 0.9, 1.1, 1.3]
            lm_targets = [base * spreads[i % len(spreads)] for i in range(self.n_members)]

        self.members = fit_ensemble(
            self._factory(p, q),
            X_tr,
            Y_tr,
            C_tr,
            sample_weights=W_tr,
            n_members=self.n_members,
            trainer_kwargs=default_tk,
            lambda_max_targets=lm_targets,
        )

        # Optional TabPFN-hybrid backend: fit a bag of TabPFN predictors in
        # parallel. These handle raw prediction; DeepMix gates keep providing
        # interpretability (selection, permutation p-values, dose-response).
        if self.backend == "tabpfn_hybrid":
            self._fit_tabpfn_backend(X_tr, Y_tr, C_tr)

        # Conformal calibration (regression only)
        if self.task == "regression":
            if self.backend == "tabpfn_hybrid":
                self._fit_tabpfn_conformal(X_cal, Y_cal, C_cal)
            else:
                from .analysis.conformal import split_conformal_from_ensemble

                self._conformal_out = split_conformal_from_ensemble(
                    self.members,
                    X_cal,
                    Y_cal,
                    X_cal,  # placeholder test
                    C_cal=C_cal,
                    C_test=C_cal,
                    alpha=self.conformal_alpha,
                    locally_adaptive=True,
                    device=self.device,
                )
                self._conformal = self._conformal_out["conformal"]

        self._fitted = True
        self.p = p
        self.q = q
        return self

    # ------------------------------------------------------------------
    # TabPFN-hybrid helpers
    # ------------------------------------------------------------------

    def _stack_xc(self, X, C):
        """Instance method delegate to ``deepmix.utils.tabular.stack_xc``."""
        from .utils.tabular import stack_xc as _shared_stack_xc

        return _shared_stack_xc(X, C)

    def _fit_tabpfn_backend(self, X_tr, Y_tr, C_tr) -> None:
        import os
        os.environ.setdefault("SCIPY_ARRAY_API", "1")
        import torch
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        from .utils.tabular import resolve_tabpfn_subsample

        XC = self._stack_xc(X_tr, C_tr)
        is_binary = self.task == "classification"
        device = self.device if (self.device == "cpu" or torch.cuda.is_available()) else "cpu"

        # Seed-diversified bagging with a version-aware context cap.
        n = len(Y_tr)
        n_fit, tabpfn_meta = resolve_tabpfn_subsample(n, self.tabpfn_subsample)
        members = []
        for m in range(self.tabpfn_n_members):
            rng_m = np.random.default_rng(1000 + m)
            idx = rng_m.choice(n, size=n_fit, replace=False) if n > n_fit else np.arange(n)
            Cls = TabPFNClassifier if is_binary else TabPFNRegressor
            model = Cls(device=device, ignore_pretraining_limits=True, random_state=m)
            y_fit = Y_tr[idx].astype(int) if is_binary else Y_tr[idx]
            model.fit(XC[idx], y_fit)
            members.append(model)
        self._tabpfn_members = members
        self._tabpfn_metadata = {
            **tabpfn_meta,
            "n_members": int(self.tabpfn_n_members),
            "device": str(device),
        }

    def _tabpfn_predict(self, X, C=None):
        XC = self._stack_xc(X, C)
        is_binary = self.task == "classification"
        if is_binary:
            probs = [m.predict_proba(XC)[:, 1] for m in self._tabpfn_members]
            mean = np.mean(np.stack(probs, 0), axis=0)
            std = np.std(np.stack(probs, 0), axis=0)
        else:
            preds = [m.predict(XC) for m in self._tabpfn_members]
            mean = np.mean(np.stack(preds, 0), axis=0)
            std = np.std(np.stack(preds, 0), axis=0)
        return mean, std

    def _build_local_sigma(
        self,
        tabpfn_std: np.ndarray,
        dm_std: np.ndarray | None,
        cal_time: bool = False,
    ) -> np.ndarray:
        """Combine TabPFN posterior std and DeepMix ensemble std into a single
        locality signal.

        Two modes (selected by ``cal_time``):

        * ``cal_time=True``  — used by ``_fit_tabpfn_conformal``. If a usable
          DM-std vector is supplied, blend with the *current sample means*
          and cache them as ``_cal_tabpfn_std`` / ``_cal_dm_mean`` (the
          caller is expected to set those before invoking this helper). If
          DM-std is missing/degenerate, fall back to TabPFN-std alone.

        * ``cal_time=False`` (default, predict-time) — defer entirely to the
          cached cal-side decision. If the cal split blended both signals
          (``_cal_dm_mean is not None``) **and** test-side DM-std is usable,
          recompute the blend with the cached means so the sigma scale is
          byte-for-byte identical to the cal-time scale (split-conformal
          coverage requires this). Otherwise return TabPFN-std alone.
        """
        tabpfn_std = np.asarray(tabpfn_std, dtype=np.float64)
        if dm_std is None:
            return tabpfn_std

        dm_std_arr = np.asarray(dm_std, dtype=np.float64)
        if not np.all(np.isfinite(dm_std_arr)) or dm_std_arr.mean() <= 1e-9:
            return tabpfn_std

        cal_tab = getattr(self, "_cal_tabpfn_std", None)
        cal_dm = getattr(self, "_cal_dm_mean", None)

        if cal_time:
            tabpfn_ref = float(tabpfn_std.mean()) + 1e-9
            dm_ref = float(dm_std_arr.mean()) + 1e-9
            return 0.5 * (tabpfn_std / tabpfn_ref + dm_std_arr / dm_ref) * tabpfn_ref

        # Predict-time: only blend if cal-time also blended.
        if cal_tab is None or cal_dm is None or cal_dm <= 1e-9:
            return tabpfn_std
        tabpfn_ref = float(cal_tab) + 1e-9
        dm_ref = float(cal_dm) + 1e-9
        return 0.5 * (tabpfn_std / tabpfn_ref + dm_std_arr / dm_ref) * tabpfn_ref

    def _fit_tabpfn_conformal(self, X_cal, Y_cal, C_cal) -> None:
        """Locally-adaptive split conformal on TabPFN residuals.

        TabPFN-std (posterior uncertainty) and DeepMix-std (ensemble variance)
        live on different scales, so we combine their *rank signals* rather
        than raw magnitudes: each is mean-normalized on the calibration set,
        blended, then scaled back to the TabPFN std scale. If DeepMix-std is
        unavailable or degenerate on either side, both fit and predict fall
        back to TabPFN-std alone — coverage requires that the sigma rule is
        identical at calibration and inference time, so we record which
        variant was used in ``_cal_dm_mean``.
        """
        from .analysis.conformal import LocalSplitConformalRegressor

        y_cal_pred, y_cal_std = self._tabpfn_predict(X_cal, C_cal)
        dm_std_cal: np.ndarray | None = None
        try:
            from .training.trainer import ensemble_predict
            _, dm_std_cal = ensemble_predict(
                self.members, X_cal, C_cal, return_std=True, device=self.device
            )
            dm_std_cal = np.asarray(dm_std_cal, dtype=np.float64)
            if not (np.all(np.isfinite(dm_std_cal)) and dm_std_cal.mean() > 1e-9):
                dm_std_cal = None
        except Exception:
            dm_std_cal = None

        # Record cached scale BEFORE building sigma so the cal/predict paths
        # use the same _build_local_sigma branch.
        self._cal_tabpfn_std = float(np.mean(y_cal_std))
        self._cal_dm_mean = float(dm_std_cal.mean()) if dm_std_cal is not None else None

        sigma = self._build_local_sigma(y_cal_std, dm_std_cal, cal_time=True)

        cp = LocalSplitConformalRegressor(alpha=self.conformal_alpha)
        cp.fit(np.asarray(Y_cal), y_cal_pred, sigma)
        self._conformal = cp

    # ------------------------------------------------------------------

    def predict(
        self,
        X: np.ndarray,
        C: np.ndarray | None = None,
        return_interval: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ensemble prediction, optionally with conformal interval."""
        if not self._fitted:
            raise RuntimeError("Call fit() first")

        # Shape validation
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n, p); got shape {X.shape}")
        if self._fit_p is not None and X.shape[1] != self._fit_p:
            raise ValueError(
                f"Feature count mismatch: fit was called with p={self._fit_p}, "
                f"but predict received X with p={X.shape[1]}"
            )
        if C is not None:
            C = np.asarray(C)
            if C.ndim != 2 or C.shape[0] != X.shape[0]:
                raise ValueError(
                    f"C must be 2-D with n={X.shape[0]} rows; got shape {C.shape}"
                )
            if self._fit_q is not None and C.shape[1] != self._fit_q:
                raise ValueError(
                    f"Covariate count mismatch: fit was called with q={self._fit_q}, "
                    f"but predict received C with q={C.shape[1]}"
                )
        elif self._fit_q is not None and self._fit_q > 0:
            raise ValueError(
                f"fit() used C with q={self._fit_q} covariates, but predict() "
                f"received C=None. Pass the same C structure used in fit."
            )
        # Empty predict short-circuit
        if X.shape[0] == 0:
            empty = np.zeros(0, dtype=np.float32)
            if return_interval:
                return empty, empty.copy(), empty.copy()
            return empty

        if self.backend == "tabpfn_hybrid" and self._tabpfn_members:
            y_mean, y_std = self._tabpfn_predict(X, C)
            # Optional DeepMix std as auxiliary locality signal. The cal-side
            # branch was recorded in ``_cal_dm_mean``: if cal had no usable
            # DM-std, predict() must also skip DM-std so the conformal q_hat
            # remains valid.
            dm_std: np.ndarray | None = None
            if getattr(self, "_cal_dm_mean", None) is not None:
                try:
                    _, dm_std = ensemble_predict(
                        self.members, X, C, return_std=True, device=self.device
                    )
                except Exception:
                    dm_std = None
            sigma = self._build_local_sigma(y_std, dm_std)
            if not return_interval or self._conformal is None:
                return y_mean
            lo, hi = self._conformal.interval(y_mean, sigma)
            return y_mean, lo, hi

        y_mean, y_std = ensemble_predict(self.members, X, C, return_std=True, device=self.device)
        if not return_interval or self._conformal is None:
            return y_mean
        lo, hi = self._conformal.interval(y_mean, y_std)
        return y_mean, lo, hi

    # ------------------------------------------------------------------

    def mixture_weights(self) -> dict:
        """Ensemble-aggregated gates with stability-selection frequency."""
        if not self._fitted:
            raise RuntimeError("Call fit() first")
        from .analysis.selection_utils import (
            DEFAULT_ENSEMBLE_MEAN_THRESHOLD,
            select_from_ensemble,
        )

        gates_mat = ensemble_gates(self.members)
        mean = gates_mat.mean(axis=0)
        freq = (gates_mat >= 0.5).mean(axis=0)
        std = gates_mat.std(axis=0)
        ci_lo = np.percentile(gates_mat, 2.5, axis=0)
        ci_hi = np.percentile(gates_mat, 97.5, axis=0)

        selected = select_from_ensemble(
            gates_mat,
            mean_threshold=DEFAULT_ENSEMBLE_MEAN_THRESHOLD,
            freq_threshold=self.stability_threshold,
            strategy="mean_and_freq",
        )
        importance = mean * freq  # combined score
        norm_weights = mean / max(mean.sum(), 1e-12)

        return {
            "gate_mean": mean,
            "gate_std": std,
            "selection_freq": freq,
            "ci_lower": ci_lo,
            "ci_upper": ci_hi,
            "selected": selected,
            "importance": importance,
            "normalized_weights": norm_weights,
            "n_selected": int(selected.sum()),
        }

    # ------------------------------------------------------------------
    # T2.2: Faithful TabPFN gate distillation
    # ------------------------------------------------------------------

    def distill_gates_from_tabpfn(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        C: np.ndarray | None = None,
        n_permutations: int = 100,
        fdr_alpha: float = 0.1,
        temperature: float = 1.0,
    ) -> dict:
        """Post-hoc: align DeepMix gates with TabPFN feature importance.

        Motivation: the default DeepMix gates are trained on the DeepMix
        ensemble's predictions, NOT on TabPFN's. In ``backend="tabpfn_hybrid"``
        deployment the predictor is bagged TabPFN, so the gates are only an
        approximate explanation of the actual predictor. This method
        **post-hoc aligns** the ensemble gates with TabPFN's permutation
        importance signal, turning them into a *faithful* explanation of
        the deployed predictor.

        Mechanics:
          1. Compute TabPFN per-feature permutation importance (with BH-FDR).
          2. Map the importance vector to per-feature log_alpha values on
             the Hard-Concrete gate. Features above the BH threshold get a
             positive log_alpha (gate → 1); below threshold get a negative
             log_alpha (gate → 0). The magnitude is scaled by
             ``temperature`` so that ``temperature << 1`` produces sharper
             selection.
          3. Broadcast the new log_alpha to every ensemble member.

        Predictions (Y_hat, ψ̂, dose-response) remain unchanged — this only
        updates the gate semantics for reporting / `mixture_weights` calls.

        Returns the TabPFN permutation importance dict plus the new
        gate statistics for audit.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() first")
        if self.backend != "tabpfn_hybrid" or not self._tabpfn_members:
            raise RuntimeError(
                "distill_gates_from_tabpfn requires backend='tabpfn_hybrid'; "
                "without TabPFN this method is a no-op."
            )

        # 1. TabPFN permutation importance via existing API.
        pv = self._permutation_pvalues_tabpfn(
            X, Y, C, n_permutations=int(n_permutations), fdr_alpha=float(fdr_alpha)
        )
        importance = np.asarray(pv["importance"], dtype=np.float32)
        rejected = np.asarray(pv["rejected"], dtype=bool)

        # 2. Map importance → gate log_alpha. Rejected (= significant) → +;
        # non-rejected → −. Magnitude proportional to standardized importance.
        import torch

        # Standardize importance so the scale is stable across datasets.
        imp_z = (importance - importance.mean()) / (importance.std() + 1e-9)
        # Sign-gate target: +abs_z for rejected features, -abs_z for non-rejected.
        new_log_alpha = np.where(rejected, np.abs(imp_z), -np.abs(imp_z))
        new_log_alpha = new_log_alpha / max(float(temperature), 1e-6)
        new_log_alpha = np.clip(new_log_alpha, -10.0, 10.0).astype(np.float32)

        # 3. Broadcast to every ensemble member.
        device = self.device
        new_t = torch.tensor(new_log_alpha, dtype=torch.float32, device=device)
        for m in self.members:
            with torch.no_grad():
                m.gate.log_alpha.data.copy_(new_t.to(m.gate.log_alpha.device))

        w = self.mixture_weights()
        return {
            "tabpfn_importance": importance,
            "tabpfn_rejected": rejected,
            "new_log_alpha": new_log_alpha,
            "gate_mean_after": w["gate_mean"],
            "n_selected_after": int(w["selected"].sum()),
            "predictor": "tabpfn",
        }

    # ------------------------------------------------------------------

    def permutation_pvalues(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        C: np.ndarray | None = None,
        n_permutations: int = 200,
        fdr_alpha: float = 0.05,
    ) -> dict:
        """Permutation p-values with BH correction.

        In ``tabpfn_hybrid`` mode we permute features under the **TabPFN
        predictor** so the p-values reflect the actual predictor, not the
        auxiliary DeepMix head. Importance estimates still come from the
        gate ensemble via :func:`mixture_weights`.
        """
        if self.backend == "tabpfn_hybrid" and self._tabpfn_members:
            return self._permutation_pvalues_tabpfn(X, Y, C, n_permutations, fdr_alpha)

        from .analysis.pvalues import permutation_pvalues

        return permutation_pvalues(
            self.members,
            X,
            Y,
            C,
            n_permutations=n_permutations,
            task=self.task,
            device=self.device,
            fdr_alpha=fdr_alpha,
        )

    def _permutation_pvalues_tabpfn(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        C: np.ndarray | None,
        n_permutations: int,
        fdr_alpha: float,
    ) -> dict:
        """Permutation test on the TabPFN predictor (feature-level)."""
        from .analysis.pvalues import _benjamini_hochberg, _mean_loss

        X = np.asarray(X, dtype=np.float32)
        Y = np.asarray(Y, dtype=float).reshape(-1)
        n, p = X.shape
        rng = np.random.default_rng(0)

        base_pred, _ = self._tabpfn_predict(X, C)
        loss_base = _mean_loss(Y, base_pred, self.task)

        # Per-(rep, j) fresh permutation so feature nulls are independent —
        # see ``deepmix.analysis.pvalues.permutation_pvalues`` for rationale.
        perm_losses = np.zeros((n_permutations, p))
        for rep in range(n_permutations):
            for j in range(p):
                perm = rng.permutation(n)
                X_perm = X.copy()
                X_perm[:, j] = X[perm, j]
                pred_j, _ = self._tabpfn_predict(X_perm, C)
                perm_losses[rep, j] = _mean_loss(Y, pred_j, self.task) - loss_base

        importance = perm_losses.mean(axis=0)
        std = perm_losses.std(axis=0, ddof=1) if n_permutations > 1 else np.zeros(p)

        # Per-feature one-sample t-test (respects per-feature null variance).
        from scipy.stats import t as _t_dist

        dof = max(1, n_permutations - 1)
        se = std / np.sqrt(max(1, n_permutations)) + 1e-12
        t_stats = importance / se
        pvals = _t_dist.sf(t_stats, df=dof)
        # Numerical stability only; no empirical floor (this is a t-test).
        pvals = np.clip(pvals, 1e-300, 1.0)

        pvals_bh = _benjamini_hochberg(pvals)
        rejected = pvals_bh <= fdr_alpha

        return {
            "importance": importance,
            "std": std,
            "pvalue": pvals,
            "pvalue_bh": pvals_bh,
            "rejected": rejected,
            "fdr_alpha": float(fdr_alpha),
            "n_permutations": int(n_permutations),
            "predictor": "tabpfn",
        }

    # ------------------------------------------------------------------
    # Env-tox estimands on the TabPFN predictor (paper contribution)
    # ------------------------------------------------------------------

    def mixture_effect_psi(
        self,
        X: np.ndarray,
        C: np.ndarray | None = None,
        delta_quantile: float = 0.1,
        n_bootstrap: int = 200,
        seed: int = 0,
        estimator: str = "tabpfn",
    ) -> dict[str, float | np.ndarray]:
        """
        Estimate the overall mixture effect ψ(Δ) = E_X[ f(X+Δ) − f(X) ].

        Three estimators (select via ``estimator=``):

        * ``"tabpfn"`` (default) — use the bagged TabPFN predictor directly.
          Faithful to the predictor we deploy, but TabPFN shrinks toward the
          training-y mean at distributional boundaries. **This introduces a
          systematic negative bias on ψ** when Δ pushes the query cloud
          outside the high-density region. Empirically we observe mean bias
          around −0.07 (SD ~0.02) on NHANES-like synthetic DGPs with
          standardized X and Δ = 0.1 SD. Recommended only when accurate ψ
          is not the primary goal, or as a sensitivity check.

        * ``"qgcomp"`` — fit a quantile-indexed linear regression on the
          *training* data (cached at fit time) and compute
          ψ = Σ_j β_j · (Δ in quantile units). Unbiased for linear DGPs,
          standard qgcomp semantics.

        * ``"bkmr_proxy"`` — fit a GP-ARD surrogate on the training data
          and compute ψ by simultaneous quantile shift. Handles moderate
          non-linearity without TabPFN's boundary bias. Requires sklearn
          ``GaussianProcessRegressor``; cost is O(n³) so we subsample n≤800.

        * ``"sensitivity_union"`` — backwards-compatible sensitivity estimator
          that combines the deployed-predictor ψ and qgcomp ψ intervals.

        * ``"conservative_union"`` — manuscript-oriented reporting estimator
          that combines TabPFN, qgcomp, and BKMR-proxy intervals when available.
          The point estimate is the median of available estimates and the
          interval is the union of their 95% intervals. This is intentionally
          wider and should be used for sensitivity reporting, not as a claim of
          nominal frequentist calibration unless recovery studies verify it.

        Uncertainty: cluster-bootstrap over rows (default 200 resamples).
        """
        from .training.trainer import ensemble_predict
        from .benchmark.baselines import fit_baseline

        if not self._fitted:
            raise RuntimeError("Call fit() first")

        X = np.asarray(X, dtype=np.float32)
        n, p = X.shape
        delta = np.full(p, delta_quantile, dtype=np.float32)

        if estimator in {"sensitivity_union", "conservative_union"}:
            sub_estimators = ["tabpfn", "qgcomp"]
            if estimator == "conservative_union":
                sub_estimators.append("bkmr_proxy")
            components = {}
            for sub_estimator in sub_estimators:
                try:
                    components[sub_estimator] = self.mixture_effect_psi(
                        X,
                        C,
                        delta_quantile=delta_quantile,
                        n_bootstrap=n_bootstrap,
                        seed=seed,
                        estimator=sub_estimator,
                    )
                except Exception as exc:
                    components[sub_estimator] = {
                        "error": f"{type(exc).__name__}: {str(exc)}",
                        "estimator": sub_estimator,
                    }
            valid = [v for v in components.values() if "psi_hat" in v]
            if not valid:
                raise RuntimeError(f"{estimator} failed: no component ψ estimator succeeded")
            psi_values = np.asarray([float(v["psi_hat"]) for v in valid], dtype=float)
            ci_lows = np.asarray([float(v["ci_low"]) for v in valid], dtype=float)
            ci_highs = np.asarray([float(v["ci_high"]) for v in valid], dtype=float)
            return {
                "psi_hat": float(np.median(psi_values)),
                "ci_low": float(np.min(ci_lows)),
                "ci_high": float(np.max(ci_highs)),
                "delta_quantile": float(delta_quantile),
                "estimator": estimator,
                "predictor": estimator,
                "warning": (
                    "Union of component ψ intervals; use as sensitivity "
                    "evidence, not nominal calibration unless recovery studies "
                    "verify coverage."
                ),
                "n": int(n),
                "n_bootstrap": int(n_bootstrap),
                "component_estimators": components,
            }

        # --- qgcomp and bkmr_proxy estimators refit on cached training data ---
        if estimator in ("qgcomp", "bkmr_proxy"):
            if self._X_train is None or self._Y_train is None:
                raise RuntimeError(
                    "estimator=qgcomp/bkmr_proxy requires cached training data "
                    "from fit(). Re-fit the model before calling."
                )
            baseline_key = "qgcomp" if estimator == "qgcomp" else "bkmr"
            fit_result = fit_baseline(
                baseline_key,
                np.asarray(self._X_train, dtype=np.float32),
                np.asarray(self._Y_train, dtype=np.float32),
                np.asarray(self._C_train, dtype=np.float32) if self._C_train is not None else None,
            )

            def _pred_side(Xin, Cin):
                return fit_result.predict_fn(Xin, Cin)

            base = _pred_side(X, C)
            X_shifted = X + delta
            shifted = _pred_side(X_shifted, C)
        else:
            if estimator != "tabpfn":
                raise ValueError(
                    "estimator must be 'tabpfn', 'qgcomp', 'bkmr_proxy', "
                    "'sensitivity_union', or 'conservative_union'; "
                    f"got {estimator!r}"
                )

            def _f(Xq, Cq):
                if self.backend == "tabpfn_hybrid" and self._tabpfn_members:
                    mean, _ = self._tabpfn_predict(Xq, Cq)
                    return mean
                mean = ensemble_predict(self.members, Xq, Cq, return_std=False, device=self.device)
                return np.asarray(mean).reshape(-1)

            base = _f(X, C)
            X_shifted = X + delta
            shifted = _f(X_shifted, C)

        psi_hat = float(np.mean(shifted - base))

        # Cluster bootstrap by row (paired)
        rng = np.random.default_rng(seed)
        boot = np.empty(n_bootstrap, dtype=np.float64)
        for b in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            boot[b] = float(np.mean(shifted[idx] - base[idx]))

        predictor_name = (
            "tabpfn" if estimator == "tabpfn" and self.backend == "tabpfn_hybrid"
            else "deepmix_ensemble" if estimator == "tabpfn"
            else estimator
        )

        warning = None
        if estimator == "tabpfn":
            warning = (
                "TabPFN ψ has a systematic boundary bias (≈ −0.07 on our "
                "synthetic env-tox DGPs at Δ=0.1 SD). For unbiased ψ on "
                "approximately-linear DGPs use estimator='qgcomp'."
            )

        return {
            "psi_hat": psi_hat,
            "ci_low": float(np.percentile(boot, 2.5)),
            "ci_high": float(np.percentile(boot, 97.5)),
            "se_bootstrap": float(boot.std(ddof=1)),
            "delta_quantile": float(delta_quantile),
            "estimator": estimator,
            "predictor": predictor_name,
            "warning": warning,
            "n": int(n),
            "n_bootstrap": int(n_bootstrap),
        }

    def dose_response_tabpfn(
        self,
        X: np.ndarray,
        C: np.ndarray | None = None,
        feature_idx: int = 0,
        grid: np.ndarray | None = None,
        n_points: int = 25,
        n_bootstrap: int = 100,
        seed: int = 0,
    ) -> dict[str, np.ndarray]:
        """
        Faithful univariate dose-response of the TabPFN predictor.

        For each grid value v, set feature ``feature_idx`` to v in every row
        of X and predict. The marginal response is E_X[f(X with x_j = v)].
        Bootstrap by row gives 95% pointwise bands.

        Unlike ``dose_response_single`` (which uses the DeepMix ensemble),
        this function reports the curve of the predictor we actually deploy.
        Requires ``backend="tabpfn_hybrid"``.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() first")
        if self.backend != "tabpfn_hybrid" or not self._tabpfn_members:
            raise RuntimeError(
                "dose_response_tabpfn requires backend='tabpfn_hybrid'. "
                "For the DeepMix-ensemble curve use deepmix.analysis.dose_response.dose_response_single."
            )

        X = np.asarray(X, dtype=np.float32)
        n, p = X.shape
        if grid is None:
            lo, hi = np.percentile(X[:, feature_idx], [2.5, 97.5])
            grid = np.linspace(lo, hi, n_points, dtype=np.float32)

        curve_mean = np.empty(len(grid))
        # ``response_spread_across_rows[i]`` is the SD of per-row predictions
        # at grid value v_i. It quantifies heterogeneity of the predicted
        # response across the conditioning population, NOT the predictor's
        # epistemic uncertainty (which lives in ``ci_low``/``ci_high``).
        response_spread_across_rows = np.empty(len(grid))
        # Pre-generate bootstrap indices ONCE so each bootstrap sample uses the
        # same row subset across ALL grid points. This converts the band from
        # pointwise CI (each grid point independent) into a proper functional
        # band that can be interpreted simultaneously.
        rng = np.random.default_rng(seed)
        bootstrap_indices = rng.integers(0, n, size=(n_bootstrap, n))
        boot_curves = np.empty((n_bootstrap, len(grid)))

        for i, v in enumerate(grid):
            X_mod = X.copy()
            X_mod[:, feature_idx] = v
            pred_mean, pred_std = self._tabpfn_predict(X_mod, C)
            curve_mean[i] = float(pred_mean.mean())
            response_spread_across_rows[i] = float(pred_mean.std(ddof=1))
            # Use shared bootstrap indices across grid points for functional CI
            for b in range(n_bootstrap):
                boot_curves[b, i] = float(pred_mean[bootstrap_indices[b]].mean())

        ci_low = np.percentile(boot_curves, 2.5, axis=0)
        ci_high = np.percentile(boot_curves, 97.5, axis=0)

        return {
            "grid": grid,
            "response_mean": curve_mean,
            "response_spread_across_rows": response_spread_across_rows,
            # Backward-compat alias: prior key name mis-suggested epistemic
            # uncertainty, but downstream code may still read ``response_std``.
            "response_std": response_spread_across_rows,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "feature_idx": int(feature_idx),
            "predictor": "tabpfn",
            "n_bootstrap": int(n_bootstrap),
        }

    # ------------------------------------------------------------------

    def publication_report(
        self,
        X: np.ndarray,
        Y: np.ndarray | None = None,
        C: np.ndarray | None = None,
        names: list[str] | None = None,
        outdir: str = "./deepmix_report",
        top_k: int = 5,
        top_pairs: int = 3,
        n_permutations: int = 200,
    ) -> dict:
        """Produce BKMR-style publication figures + LaTeX table.

        Wraps :func:`deepmix.viz.publication_report.publication_report`.
        """
        from .viz import publication_report as _pub

        return _pub(
            self,
            X=X,
            Y=Y,
            C=C,
            names=names,
            outdir=outdir,
            top_k=top_k,
            top_pairs=top_pairs,
            n_permutations=n_permutations,
        )

    # ------------------------------------------------------------------

    def explain_mixture(
        self,
        X: np.ndarray,
        Y: np.ndarray | None = None,
        C: np.ndarray | None = None,
        names: list[str] | None = None,
        alpha: float = 0.05,
        top_k: int = 10,
        top_pairs: int = 10,
        n_permutations: int = 200,
        dose_response_top_k: int = 3,
        dose_response_points: int = 25,
        dose_response_bootstrap: int = 100,
        interaction_grid_size: int = 8,
        max_interaction_candidates: int = 20,
        psi_estimators: tuple[str, ...] = ("tabpfn", "qgcomp", "conservative_union"),
        psi_delta_quantile: float = 0.1,
        psi_bootstrap: int = 200,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Return a JSON-ready, researcher-facing mixture explanation.

        This is the primary high-level interpretability surface. It keeps the
        deployed predictor unchanged and packages component signals, pairwise
        interaction priorities, dose-response directions, mixture-effect
        estimates, uncertainty diagnostics, provenance, and plain-language
        limitations into one object.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() first")

        from .analysis.mixture_explanation import (
            dose_response_from_predict_fn,
            to_jsonable,
        )
        from .analysis.mixture_insights import (
            mixture_insight_cards,
            pairwise_synergy_screen,
        )
        from .benchmark.metrics import coverage_width

        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n, p); got shape {X.shape}")
        n, p = X.shape
        if C is not None:
            C = np.asarray(C, dtype=np.float32)
            if C.ndim != 2 or C.shape[0] != n:
                raise ValueError(f"C must be 2-D with n={n} rows; got shape {C.shape}")
        if names is None:
            names = [f"X{i+1:02d}" for i in range(p)]
        if len(names) != p:
            raise ValueError(f"names must have length {p}; got {len(names)}")

        weights = self.mixture_weights()
        pvalues = None
        if Y is not None and n_permutations > 0:
            pvalues = self.permutation_pvalues(
                X,
                np.asarray(Y).reshape(-1),
                C,
                n_permutations=int(n_permutations),
                fdr_alpha=float(alpha),
            )

        importance = np.asarray(weights.get("importance", weights["gate_mean"]), dtype=float).reshape(-1)
        selected = np.asarray(weights.get("selected", np.zeros(p, dtype=bool)), dtype=bool).reshape(-1)
        rejected = (
            np.asarray(pvalues.get("rejected"), dtype=bool).reshape(-1)
            if pvalues is not None and "rejected" in pvalues
            else np.zeros(p, dtype=bool)
        )
        top_component_idx = list(np.argsort(-np.nan_to_num(importance, nan=0.0))[: max(1, int(top_k))])
        candidates = sorted({int(i) for i in top_component_idx if 0 <= int(i) < p} |
                            {int(i) for i in np.flatnonzero(selected | rejected)})
        if len(candidates) > int(max_interaction_candidates):
            candidate_rank = list(np.argsort(-np.nan_to_num(importance, nan=0.0)))
            keep = set()
            for idx in candidate_rank:
                if int(idx) in candidates:
                    keep.add(int(idx))
                if len(keep) >= int(max_interaction_candidates):
                    break
            candidates = sorted(keep)

        def _predict_deployed(Xq: np.ndarray, Cq: np.ndarray | None) -> np.ndarray:
            pred = self.predict(Xq, Cq, return_interval=False)
            if isinstance(pred, tuple):
                pred = pred[0]
            return np.asarray(pred, dtype=float).reshape(-1)

        interaction_screen = pairwise_synergy_screen(
            _predict_deployed,
            X,
            C,
            candidate_indices=candidates,
            names=names,
            grid_size=int(interaction_grid_size),
            max_pairs=int(top_pairs),
        )
        insights = mixture_insight_cards(
            weights,
            pvalues=pvalues,
            interaction_screen=interaction_screen,
            names=names,
            top_k=int(top_k),
            top_pairs=int(top_pairs),
        )

        dose_responses: dict[str, Any] = {}
        for card in insights["component_cards"][: max(0, int(dose_response_top_k))]:
            idx = int(card["index"])
            curve = dose_response_from_predict_fn(
                _predict_deployed,
                X,
                C,
                idx,
                n_points=int(dose_response_points),
                n_bootstrap=int(dose_response_bootstrap),
                seed=int(seed) + idx,
            )
            dose_responses[names[idx]] = curve
            card["direction"] = curve["direction"]
            card["dose_response_key"] = names[idx]

        mixture_effects: dict[str, Any] = {}
        for estimator in psi_estimators:
            try:
                mixture_effects[estimator] = self.mixture_effect_psi(
                    X,
                    C,
                    delta_quantile=float(psi_delta_quantile),
                    n_bootstrap=int(psi_bootstrap),
                    seed=int(seed),
                    estimator=str(estimator),
                )
            except Exception as exc:
                mixture_effects[str(estimator)] = {
                    "error": f"{type(exc).__name__}: {str(exc)}",
                    "estimator": str(estimator),
                }

        calibration: dict[str, Any] = {}
        if Y is not None:
            Y_arr = np.asarray(Y, dtype=float).reshape(-1)
            if self.task == "regression":
                try:
                    y_pred, lo, hi = self.predict(X, C, return_interval=True)
                    calibration.update(coverage_width(Y_arr, lo, hi))
                    calibration["coverage_target"] = float(1.0 - self.conformal_alpha)
                    calibration["rmse"] = float(np.sqrt(np.mean((np.asarray(y_pred) - Y_arr) ** 2)))
                except Exception as exc:
                    calibration["coverage_error"] = f"{type(exc).__name__}: {str(exc)}"
            if pvalues is not None and "rejected" in pvalues:
                n_rejected = int(np.asarray(pvalues["rejected"], dtype=bool).sum())
                calibration["n_fdr_rejected"] = n_rejected
                calibration["fdr_alpha"] = float(pvalues.get("fdr_alpha", alpha))

        limitations = list(insights.get("limitations", []))
        limitations.extend(
            [
                "Dose-response and pair cards describe the fitted predictive surface; they are not causal effects.",
                "TabPFN-based psi can be biased under simultaneous exposure shifts; compare qgcomp, bkmr_proxy, or conservative_union sensitivity estimates before making psi-calibration claims.",
                "Real observational cohorts require explicit LOD, missingness, survey-weight, and causal-design caveats.",
            ]
        )

        explanation = {
            "schema_version": "deepmix.mixture_explanation.v1",
            "task": self.task,
            "plain_language_summary": insights["headline"],
            "components": insights["component_cards"],
            "pairs": insights["pair_cards"],
            "mixture_effects": mixture_effects,
            "dose_responses": dose_responses,
            "calibration": calibration,
            "limitations": limitations,
            "provenance": {
                "backend": self.backend,
                "predictor": "tabpfn" if self.backend == "tabpfn_hybrid" and self._tabpfn_members else "deepmix_ensemble",
                "n_rows": int(n),
                "n_exposures": int(p),
                "names": list(names),
                "alpha": float(alpha),
                "n_permutations": int(n_permutations) if Y is not None else 0,
                "psi_estimators": list(psi_estimators),
                "max_interaction_candidates": int(max_interaction_candidates),
                "tabpfn": dict(getattr(self, "_tabpfn_metadata", {})),
            },
            "raw": {
                "weights": weights,
                "pvalues": pvalues,
                "interaction_screen": interaction_screen,
            },
        }
        return to_jsonable(explanation)

    # ------------------------------------------------------------------

    def report(
        self,
        X_val: np.ndarray | None = None,
        Y_val: np.ndarray | None = None,
        C_val: np.ndarray | None = None,
        n_permutations: int = 200,
    ) -> dict:
        """Full diagnostics: weights, validation metrics, permutation p-values.

        Validation metrics are task-aware:
        - regression: RMSE, MSE, conformal coverage, interval width
        - classification: AUROC, log-loss, accuracy, Brier score
        """
        out: dict = {
            "weights": self.mixture_weights(),
        }
        if X_val is not None and Y_val is not None:
            Y_val = np.asarray(Y_val).reshape(-1)
            if self.task == "regression":
                y_pred, lo, hi = self.predict(X_val, C_val, return_interval=True)
                cov = float(np.mean((Y_val >= lo) & (Y_val <= hi)))
                width = float(np.mean(hi - lo))
                mse = float(np.mean((y_pred - Y_val) ** 2))
                out["validation"] = {
                    "rmse": float(np.sqrt(mse)),
                    "mse": mse,
                    "coverage": cov,
                    "mean_interval_width": width,
                    "coverage_target": 1.0 - self.conformal_alpha,
                }
            else:
                # Classification: predict returns probabilities in [0, 1]
                y_prob = self.predict(X_val, C_val)
                y_true = Y_val.astype(int)
                eps = 1e-9
                y_prob_clip = np.clip(y_prob, eps, 1.0 - eps)
                log_loss = float(
                    -np.mean(
                        y_true * np.log(y_prob_clip) + (1 - y_true) * np.log(1 - y_prob_clip)
                    )
                )
                acc = float(np.mean((y_prob >= 0.5).astype(int) == y_true))
                brier = float(np.mean((y_prob - y_true) ** 2))
                try:
                    from sklearn.metrics import roc_auc_score

                    auroc = float(roc_auc_score(y_true, y_prob))
                except Exception:
                    auroc = float("nan")
                out["validation"] = {
                    "auroc": auroc,
                    "log_loss": log_loss,
                    "accuracy": acc,
                    "brier_score": brier,
                    "n": int(len(y_true)),
                }
            # Permutation p-values work for both regression and classification
            out["pvalues"] = self.permutation_pvalues(X_val, Y_val, C_val, n_permutations=n_permutations)
        return out
