from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import pandas as pd
except ModuleNotFoundError as e:  # pragma: no cover
    raise ModuleNotFoundError(
        "deepmix.fit requires pandas. Install with `pip install -e '.[data]'`."
    ) from e

from ..baselines.ols import fit_ols
from ..baselines.qgcomp import fit_qgcomp
from ..baselines.wqs import fit_wqs
from ..causal.shift_dr import estimate_shift_dr
from ..models.imn_regressor import (
    DeepMixRegressor,
    TrainConfig,
    train_deepmix_early_stopping,
)
from ..models.mixture_transformer import EMTRegressor
from .external_baselines import (
    _fit_predict_bkmr_r,
    _fit_predict_bqmr_bayesqr_r,
    _fit_predict_bqmr_proxy,
)
from .fairness import (
    _evaluate_fairness_binary,
    _set_all_trainable,
    _set_emt_probe_trainable,
    _set_requires_grad,
)
from .interpretability import (
    _build_interaction_surfaces,
    _build_univariate_dose_response_curves,
    _compute_deepmix_shap,
    _deepmix_mean_grads,
    _deepmix_overall_effect_delta,
    _deepmix_predict_mc_dropout,
)
from .preprocessing import (
    Standardizer,
    _apply_exposure_preprocess,
    _apply_quantile_binner,
    _fit_quantile_binner,
    _fit_standardizer,
    _kfold_indices,
    _load_descriptor_matrix,
    _mse,
    _prepare_sample_weights,
    _resolve_dataframe,
    _split_train_val,
    _to_numeric_frame,
    _weighted_mse,
)
from .robustness import _evaluate_missing_robustness, _evaluate_noise_robustness


def _bh_selected(pvals: np.ndarray, alpha: float) -> np.ndarray:
    p = np.asarray(pvals, dtype=float).reshape(-1)
    out = np.zeros_like(p, dtype=bool)
    if p.size == 0:
        return out
    order = np.argsort(p)
    ranked = p[order]
    m = float(len(ranked))
    thresh = (np.arange(1, len(ranked) + 1, dtype=float) / m) * float(alpha)
    ok = np.where(ranked <= thresh)[0]
    if ok.size == 0:
        return out
    k = int(np.max(ok))
    out[order[: k + 1]] = True
    return out


def _impute_with_train_median(
    *,
    Xtr: np.ndarray,
    Xte: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    med = np.nanmedian(np.asarray(Xtr, dtype=float), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr2 = np.asarray(Xtr, dtype=float).copy()
    Xte2 = np.asarray(Xte, dtype=float).copy()
    if np.isnan(Xtr2).any():
        rr, cc = np.where(np.isnan(Xtr2))
        Xtr2[rr, cc] = med[cc]
    if np.isnan(Xte2).any():
        rr, cc = np.where(np.isnan(Xte2))
        Xte2[rr, cc] = med[cc]
    return Xtr2, Xte2, med


def _deepmix_permutation_importance(
    *,
    model: Any,
    Xte_cont: np.ndarray,
    Cte: np.ndarray | None,
    yte: np.ndarray,
    yhat_base: np.ndarray,
    exposures: list[str],
    ols: Any,
    deepmix_linear_head: bool,
    x_to_dm: Any,
    device: str,
    repeats: int,
    alpha: float,
    seed: int,
) -> dict[str, Any]:
    n, p = Xte_cont.shape
    if n == 0 or p == 0 or int(repeats) <= 0:
        return {"enabled": False, "reason": "empty_inputs_or_zero_repeats"}

    base_mse = float(_mse(yte, yhat_base))
    rng = np.random.default_rng(int(seed))
    deltas = np.zeros((p, int(repeats)), dtype=float)

    def _predict_full(Xc: np.ndarray) -> np.ndarray:
        Xdm = x_to_dm(Xc)
        y_resid = model.predict(Xdm, Cte, device=device)
        if deepmix_linear_head:
            feats = Xc if Cte is None else np.concatenate([Xc, Cte], axis=1)
            return ols.predict(feats).astype(float) + np.asarray(y_resid, dtype=float)
        return np.asarray(y_resid, dtype=float)

    for j in range(p):
        for r in range(int(repeats)):
            perm = rng.permutation(n)
            Xp = np.asarray(Xte_cont, dtype=float).copy()
            Xp[:, j] = Xp[perm, j]
            yhat_p = _predict_full(Xp)
            deltas[j, r] = float(_mse(yte, yhat_p) - base_mse)

    pvals = np.array(
        [(1.0 + float(np.sum(deltas[j] <= 0.0))) / (1.0 + float(repeats)) for j in range(p)],
        dtype=float,
    )
    mean_delta = np.mean(deltas, axis=1)
    std_delta = np.std(deltas, axis=1, ddof=1) if int(repeats) > 1 else np.zeros_like(mean_delta)
    bonf = float(alpha) / float(max(1, p))
    sel_bonf = pvals <= bonf
    sel_bh = _bh_selected(pvals, alpha=float(alpha))

    rows: list[dict[str, Any]] = []
    for j in range(p):
        rows.append(
            {
                "exposure": str(exposures[j]),
                "delta_mse_mean": float(mean_delta[j]),
                "delta_mse_std": float(std_delta[j]),
                "pvalue_one_sided": float(pvals[j]),
                "selected_bonferroni": bool(sel_bonf[j]),
                "selected_bh_fdr": bool(sel_bh[j]),
            }
        )
    rows = sorted(rows, key=lambda r: -float(r["delta_mse_mean"]))
    return {
        "enabled": True,
        "method": "permutation_delta_mse",
        "repeats": int(repeats),
        "alpha": float(alpha),
        "base_mse": float(base_mse),
        "bonferroni_alpha": float(bonf),
        "rows": rows,
    }


def fit_gaussian_tabular(
    *,
    data_path: Path,
    outcome: str,
    exposures: list[str],
    confounders: list[str] | None = None,
    interactions: bool = False,
    standardize: bool = True,
    dropna: bool = True,
    test_frac: float = 0.2,
    seed: int = 0,
    epochs: int = 500,
    lr: float = 1e-3,
    batch_size: int = 256,
    weight_decay: float = 0.0,
    hidden_dim: int = 32,
    model_arch: str = "imn",
    exposure_dropout: float = 0.0,
    mc_dropout_samples: int = 0,
    tf_n_heads: int = 4,
    tf_n_layers: int = 2,
    tf_ff_mult: float = 2.0,
    tf_dropout: float = 0.1,
    emt_quantile_bins: int = 1,
    emt_use_vsn: bool = False,
    emt_vsn_hidden: int = 32,
    emt_attention_l1: float = 0.0,
    emt_gate_l1: float = 0.0,
    emt_monotonicity: float = 0.0,
    emt_monotonicity_delta: float = 0.05,
    emt_use_cnn_stem: bool = False,
    emt_cnn_kernel_size: int = 3,
    emt_use_cross_attention: bool = False,
    emt_pairwise_l1: float = 0.0,
    emt_pairwise_topk: int = 0,
    emt_pairwise_symmetric_forward: bool = True,
    emt_pairwise_symmetry: float = 0.0,
    emt_token_dropout: float = 0.0,
    emt_gate_entropy: float = 0.0,
    emt_component_balance: float = 0.0,
    emt_component_balance_target: float = 0.5,
    chemical_descriptor_path: Path | None = None,
    descriptor_id_col: str = "exposure",
    descriptor_cols: list[str] | None = None,
    q: int = 4,
    wqs_direction: str = "auto",
    device: str = "auto",
    tune_optuna: bool = False,
    optuna_trials: int = 15,
    optuna_cv_folds: int = 5,
    optuna_timeout_sec: float | None = None,
    optuna_epochs: int | None = None,
    optuna_weighted_metric: bool = False,
    deepmix_linear_head: bool = True,
    val_frac: float = 0.15,
    early_stopping_patience: int = 30,
    early_stopping_min_delta: float = 0.0,
    sample_weight_col: str | None = None,
    sample_weight_clip_tail: float = 0.01,
    exposure_winsorize_tail: float = 0.0,
    exposure_log1p: bool = False,
    missing_strategy: str = "complete_case",
    include_ml_baselines: bool = False,
    rf_n_estimators: int = 600,
    rf_max_depth: int | None = None,
    rf_min_samples_leaf: int = 1,
    rf_perm_repeats: int = 8,
    include_shap: bool = False,
    shap_max_samples: int = 500,
    shap_background_samples: int = 100,
    shap_kernel_nsamples: int = 200,
    deepmix_shap_method: str = "auto",
    importance_permutation: bool = False,
    importance_permutation_repeats: int = 120,
    importance_alpha: float = 0.05,
    dose_response: bool = False,
    dose_response_grid: int = 41,
    interaction_surface: bool = False,
    interaction_surface_grid: int = 21,
    interaction_surface_topk: int = 1,
    bkmr_baseline: bool = False,
    bkmr_iter: int = 600,
    bkmr_train_max_n: int = 800,
    bkmr_sel_start: int | None = None,
    bkmr_sel_step: int = 10,
    bkmr_rscript_bin: str = "Rscript",
    bqmr_proxy: bool = False,
    bqmr_quantile: float = 0.5,
    bqmr_bayes: bool = False,
    bqmr_bayes_ndraw: int = 4000,
    bqmr_bayes_keep: int = 20,
    bqmr_bayes_rscript_bin: str = "Rscript",
    missing_robustness: bool = False,
    missing_rates: list[float] | None = None,
    missing_repeats: int = 5,
    noise_robustness: bool = False,
    noise_sigmas: list[float] | None = None,
    noise_repeats: int = 5,
    fairness_eval: bool = False,
    fairness_sensitive_cols: list[str] | None = None,
    fairness_label_quantile: float = 0.75,
    fairness_positive_above: bool = True,
    fairness_min_group_n: int = 50,
    fairness_mitigation: str = "none",
    fairness_mitigation_models: list[str] | None = None,
    fairness_mitigation_grid_size: int = 31,
    fairness_mitigation_max_iters: int = 4,
    fairness_mitigation_error_weight: float = 0.25,
    fairness_mitigation_dpd_weight: float = 1.0,
    fairness_mitigation_eod_weight: float = 1.0,
    pretrain_epochs: int = 0,
    pretrain_lr: float | None = None,
    pretrain_weight_decay: float | None = None,
    pretrain_mode: str = "standard",
    pretrain_probe_epochs: int = 60,
    pretrain_probe_lr: float | None = None,
    finetune_train_max_n: int | None = None,
    causal_dr: bool = True,
    causal_delta: float = 0.5,
    causal_ratio_clip: float = 100.0,
    out_path: Path | None = None,
) -> dict[str, Any]:
    if not exposures:
        raise ValueError("exposures must be a non-empty list")
    confounders = confounders or []
    fairness_sensitive_cols = [] if fairness_sensitive_cols is None else [str(c) for c in fairness_sensitive_cols]
    fairness_mitigation_models = (
        [] if fairness_mitigation_models is None else [str(c) for c in fairness_mitigation_models]
    )
    if fairness_eval and not fairness_sensitive_cols:
        fairness_sensitive_cols = [str(c) for c in confounders]
    model_arch = str(model_arch).strip().lower()
    if model_arch not in ("imn", "emt"):
        raise ValueError("model_arch must be one of: imn, emt")
    if int(tf_n_heads) <= 0:
        raise ValueError("tf_n_heads must be > 0")
    if int(tf_n_layers) <= 0:
        raise ValueError("tf_n_layers must be > 0")
    if float(tf_ff_mult) <= 0:
        raise ValueError("tf_ff_mult must be > 0")
    if float(tf_dropout) < 0.0 or float(tf_dropout) >= 1.0:
        raise ValueError("tf_dropout must be in [0, 1)")
    if int(emt_quantile_bins) < 1:
        raise ValueError("emt_quantile_bins must be >= 1")
    if int(emt_vsn_hidden) <= 0:
        raise ValueError("emt_vsn_hidden must be > 0")
    if float(emt_attention_l1) < 0.0:
        raise ValueError("emt_attention_l1 must be >= 0")
    if float(emt_gate_l1) < 0.0:
        raise ValueError("emt_gate_l1 must be >= 0")
    if float(emt_monotonicity) < 0.0:
        raise ValueError("emt_monotonicity must be >= 0")
    if float(emt_monotonicity_delta) <= 0.0:
        raise ValueError("emt_monotonicity_delta must be > 0")
    if int(emt_cnn_kernel_size) <= 0 or int(emt_cnn_kernel_size) % 2 == 0:
        raise ValueError("emt_cnn_kernel_size must be an odd positive integer")
    if float(emt_pairwise_l1) < 0.0:
        raise ValueError("emt_pairwise_l1 must be >= 0")
    if int(emt_pairwise_topk) < 0:
        raise ValueError("emt_pairwise_topk must be >= 0")
    if float(emt_pairwise_symmetry) < 0.0:
        raise ValueError("emt_pairwise_symmetry must be >= 0")
    if float(emt_token_dropout) < 0.0 or float(emt_token_dropout) >= 1.0:
        raise ValueError("emt_token_dropout must be in [0, 1)")
    if float(emt_gate_entropy) < 0.0:
        raise ValueError("emt_gate_entropy must be >= 0")
    if float(emt_component_balance) < 0.0:
        raise ValueError("emt_component_balance must be >= 0")
    if float(emt_component_balance_target) < 0.0 or float(emt_component_balance_target) > 1.0:
        raise ValueError("emt_component_balance_target must be in [0, 1]")
    if model_arch == "emt" and (int(hidden_dim) % int(tf_n_heads) != 0):
        raise ValueError("For EMT, hidden_dim must be divisible by tf_n_heads")
    if int(pretrain_epochs) < 0:
        raise ValueError("pretrain_epochs must be >= 0")
    pretrain_mode = str(pretrain_mode).strip().lower()
    if pretrain_mode not in ("standard", "repr_probe"):
        raise ValueError("pretrain_mode must be one of: standard, repr_probe")
    if int(pretrain_probe_epochs) < 0:
        raise ValueError("pretrain_probe_epochs must be >= 0")
    if pretrain_lr is not None and float(pretrain_lr) <= 0:
        raise ValueError("pretrain_lr must be > 0")
    if pretrain_probe_lr is not None and float(pretrain_probe_lr) <= 0:
        raise ValueError("pretrain_probe_lr must be > 0")
    if pretrain_weight_decay is not None and float(pretrain_weight_decay) < 0:
        raise ValueError("pretrain_weight_decay must be >= 0")
    if finetune_train_max_n is not None and int(finetune_train_max_n) <= 0:
        raise ValueError("finetune_train_max_n must be > 0")
    if wqs_direction not in ("auto", "positive", "negative"):
        raise ValueError("wqs_direction must be one of: auto, positive, negative")
    if int(interaction_surface_grid) < 3:
        raise ValueError("interaction_surface_grid must be >= 3")
    if int(dose_response_grid) < 3:
        raise ValueError("dose_response_grid must be >= 3")
    if int(shap_max_samples) <= 0:
        raise ValueError("shap_max_samples must be > 0")
    if int(shap_background_samples) <= 0:
        raise ValueError("shap_background_samples must be > 0")
    if int(shap_kernel_nsamples) <= 0:
        raise ValueError("shap_kernel_nsamples must be > 0")
    missing_strategy = str(missing_strategy).strip().lower()
    if missing_strategy not in ("complete_case", "median_impute", "median_indicator"):
        raise ValueError("missing_strategy must be one of: complete_case, median_impute, median_indicator")
    if int(importance_permutation_repeats) <= 0:
        raise ValueError("importance_permutation_repeats must be > 0")
    if float(importance_alpha) <= 0.0 or float(importance_alpha) >= 1.0:
        raise ValueError("importance_alpha must be in (0,1)")
    if int(bkmr_iter) <= 0:
        raise ValueError("bkmr_iter must be > 0")
    if int(bkmr_train_max_n) <= 0:
        raise ValueError("bkmr_train_max_n must be > 0")
    if int(bkmr_sel_step) <= 0:
        raise ValueError("bkmr_sel_step must be > 0")
    if bqmr_proxy and not (0.0 < float(bqmr_quantile) < 1.0):
        raise ValueError("bqmr_quantile must be in (0, 1)")
    if bqmr_bayes and not (0.0 < float(bqmr_quantile) < 1.0):
        raise ValueError("bqmr_quantile must be in (0, 1)")
    if int(bqmr_bayes_ndraw) < 200:
        raise ValueError("bqmr_bayes_ndraw must be >= 200")
    if int(bqmr_bayes_keep) <= 0:
        raise ValueError("bqmr_bayes_keep must be > 0")
    if int(missing_repeats) <= 0:
        raise ValueError("missing_repeats must be > 0")
    if missing_rates is None:
        missing_rates = [0.1, 0.2, 0.3]
    missing_rates = [float(x) for x in missing_rates]
    if not missing_rates:
        missing_rates = [0.1, 0.2, 0.3]
    for r in missing_rates:
        if r < 0.0 or r >= 1.0:
            raise ValueError("Each missing rate must be in [0, 1)")
    if int(noise_repeats) <= 0:
        raise ValueError("noise_repeats must be > 0")
    if noise_sigmas is None:
        noise_sigmas = [0.05, 0.1, 0.2]
    noise_sigmas = [float(x) for x in noise_sigmas]
    if not noise_sigmas:
        noise_sigmas = [0.05, 0.1, 0.2]
    for s in noise_sigmas:
        if s < 0.0:
            raise ValueError("Each noise sigma must be >= 0")
    if not (0.0 < float(fairness_label_quantile) < 1.0):
        raise ValueError("fairness_label_quantile must be in (0,1)")
    if int(fairness_min_group_n) <= 0:
        raise ValueError("fairness_min_group_n must be > 0")
    fairness_mitigation = str(fairness_mitigation).strip().lower()
    if fairness_mitigation not in ("none", "group_threshold"):
        raise ValueError("fairness_mitigation must be one of: none, group_threshold")
    if int(fairness_mitigation_grid_size) < 5:
        raise ValueError("fairness_mitigation_grid_size must be >= 5")
    if int(fairness_mitigation_max_iters) <= 0:
        raise ValueError("fairness_mitigation_max_iters must be > 0")
    if float(fairness_mitigation_error_weight) < 0.0:
        raise ValueError("fairness_mitigation_error_weight must be >= 0")
    if float(fairness_mitigation_dpd_weight) < 0.0:
        raise ValueError("fairness_mitigation_dpd_weight must be >= 0")
    if float(fairness_mitigation_eod_weight) < 0.0:
        raise ValueError("fairness_mitigation_eod_weight must be >= 0")
    if float(exposure_dropout) < 0.0 or float(exposure_dropout) >= 1.0:
        raise ValueError("exposure_dropout must be in [0, 1)")
    if int(mc_dropout_samples) < 0:
        raise ValueError("mc_dropout_samples must be >= 0")
    if sample_weight_col is not None and sample_weight_col in exposures:
        raise ValueError("sample_weight_col must not overlap with exposures")
    if sample_weight_col is not None and sample_weight_col in confounders:
        raise ValueError("sample_weight_col must not overlap with confounders")

    df = _resolve_dataframe(Path(data_path))
    cols = [outcome] + list(exposures) + list(confounders)
    if sample_weight_col is not None:
        cols.append(sample_weight_col)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in data: {missing}")
    missing_sensitive = [c for c in fairness_sensitive_cols if c not in df.columns]
    if missing_sensitive:
        raise ValueError(f"Missing fairness sensitive columns in data: {missing_sensitive}")

    df_num = _to_numeric_frame(df, cols)
    raw_missing_rates = {
        str(c): float(pd.to_numeric(df_num[str(c)], errors="coerce").isna().mean()) for c in cols
    }
    if sample_weight_col is not None:
        sw_raw = df_num[sample_weight_col].to_numpy(dtype=float)
        bad = ~np.isfinite(sw_raw) | (sw_raw <= 0.0)
        if np.any(bad):
            df_num.loc[bad, sample_weight_col] = np.nan
    n0 = int(df_num.shape[0])
    required_nonmissing = [str(outcome)]
    if sample_weight_col is not None:
        required_nonmissing.append(str(sample_weight_col))
    if missing_strategy == "complete_case":
        if dropna:
            df_num = df_num.dropna()
        elif bool(df_num.isna().any().any()):
            raise ValueError(
                "NaNs detected with dropna=False and missing_strategy=complete_case. "
                "Use missing_strategy=median_impute or median_indicator."
            )
    else:
        if dropna:
            df_num = df_num.dropna(subset=required_nonmissing)
        else:
            miss_req = df_num[required_nonmissing].isna().any(axis=1)
            if bool(miss_req.any()):
                df_num = df_num.loc[~miss_req].copy()
    df_fair = df.loc[df_num.index, fairness_sensitive_cols].copy() if fairness_sensitive_cols else None
    df_num = df_num.reset_index(drop=True)
    if df_fair is not None:
        df_fair = df_fair.reset_index(drop=True)
    n1 = int(df_num.shape[0])

    y = df_num[outcome].to_numpy(dtype=float)
    X = df_num[list(exposures)].to_numpy(dtype=float)
    C = df_num[list(confounders)].to_numpy(dtype=float) if confounders else None
    confounders_effective = [str(c) for c in confounders]
    sw = df_num[sample_weight_col].to_numpy(dtype=float) if sample_weight_col is not None else None
    descriptor_matrix: np.ndarray | None = None
    descriptor_feature_names: list[str] = []
    if chemical_descriptor_path is not None:
        descriptor_matrix, descriptor_feature_names = _load_descriptor_matrix(
            path=Path(chemical_descriptor_path),
            exposures=list(exposures),
            id_col=str(descriptor_id_col),
            descriptor_cols=(None if descriptor_cols is None else list(descriptor_cols)),
        )

    rng = np.random.default_rng(int(seed))
    idx = rng.permutation(X.shape[0])
    n_test = int(round(float(test_frac) * X.shape[0]))
    te_idx = idx[:n_test]
    tr_idx = idx[n_test:]

    Xtr, Xte = X[tr_idx], X[te_idx]
    ytr, yte = y[tr_idx], y[te_idx]
    fair_tr = None if df_fair is None else df_fair.iloc[tr_idx].reset_index(drop=True)
    fair_te = None if df_fair is None else df_fair.iloc[te_idx].reset_index(drop=True)
    if C is not None:
        Ctr, Cte = C[tr_idx], C[te_idx]
    else:
        Ctr, Cte = None, None
    if sw is not None:
        swtr_raw, swte_raw = sw[tr_idx], sw[te_idx]
        swtr, swte = _prepare_sample_weights(swtr_raw, swte_raw, clip_tail=float(sample_weight_clip_tail))
    else:
        swtr, swte = None, None

    missing_info: dict[str, Any] = {
        "strategy": str(missing_strategy),
        "dropna": bool(dropna),
        "rows_before_filter": int(n0),
        "rows_after_filter": int(n1),
        "rows_dropped": int(n0 - n1),
        "raw_missing_rates": raw_missing_rates,
        "imputation_enabled": bool(missing_strategy != "complete_case"),
    }
    if missing_strategy != "complete_case":
        miss_x_tr = np.isnan(Xtr)
        miss_x_te = np.isnan(Xte)
        Xtr, Xte, med_x = _impute_with_train_median(Xtr=Xtr, Xte=Xte)

        miss_c_tr = None if Ctr is None else np.isnan(Ctr)
        miss_c_te = None if Cte is None else np.isnan(Cte)
        med_c = np.array([], dtype=float)
        if Ctr is not None:
            Ctr, Cte, med_c = _impute_with_train_median(Xtr=Ctr, Xte=Cte)

        indicator_names: list[str] = []
        if missing_strategy == "median_indicator":
            x_ind_tr = miss_x_tr.astype(float)
            x_ind_te = miss_x_te.astype(float)
            x_ind_names = [f"{str(c)}__missing" for c in exposures]
            c_ind_names: list[str] = []
            c_ind_tr = np.zeros((Xtr.shape[0], 0), dtype=float)
            c_ind_te = np.zeros((Xte.shape[0], 0), dtype=float)
            if miss_c_tr is not None and miss_c_te is not None:
                c_ind_tr = miss_c_tr.astype(float)
                c_ind_te = miss_c_te.astype(float)
                c_ind_names = [f"{str(c)}__missing" for c in confounders]
            ind_tr = np.concatenate([x_ind_tr, c_ind_tr], axis=1)
            ind_te = np.concatenate([x_ind_te, c_ind_te], axis=1)
            if Ctr is None:
                Ctr = ind_tr
                Cte = ind_te
            else:
                Ctr = np.concatenate([Ctr, ind_tr], axis=1)
                Cte = np.concatenate([Cte, ind_te], axis=1)
            indicator_names = x_ind_names + c_ind_names
            confounders_effective = confounders_effective + indicator_names

        missing_info.update(
            {
                "x_missing_frac_train": float(np.mean(miss_x_tr)) if miss_x_tr.size else 0.0,
                "x_missing_frac_test": float(np.mean(miss_x_te)) if miss_x_te.size else 0.0,
                "c_missing_frac_train": (
                    float(np.mean(miss_c_tr)) if (miss_c_tr is not None and miss_c_tr.size) else 0.0
                ),
                "c_missing_frac_test": (
                    float(np.mean(miss_c_te)) if (miss_c_te is not None and miss_c_te.size) else 0.0
                ),
                "x_train_medians": {str(exposures[i]): float(med_x[i]) for i in range(len(exposures))},
                "c_train_medians": {
                    str(confounders[i]): float(med_c[i]) for i in range(len(confounders))
                }
                if len(confounders) > 0
                else {},
                "indicator_feature_count": int(len(indicator_names)),
                "indicator_features": indicator_names,
            }
        )

    Xtr, Xte = _apply_exposure_preprocess(
        Xtr,
        Xte,
        winsorize_tail=float(exposure_winsorize_tail),
        log1p=bool(exposure_log1p),
    )

    if standardize:
        xsc = _fit_standardizer(Xtr)
        Xtr = xsc.transform(Xtr)
        Xte = xsc.transform(Xte)
        if Ctr is not None:
            csc = _fit_standardizer(Ctr)
            Ctr = csc.transform(Ctr)
            Cte = csc.transform(Cte)

    # DeepMix/EMT-specific tokenizer path (baselines remain on continuous standardized X).
    emt_bin_edges: list[np.ndarray] | None = None
    Xtr_dm = Xtr
    Xte_dm = Xte
    if model_arch == "emt" and int(emt_quantile_bins) > 1:
        emt_bin_edges = _fit_quantile_binner(Xtr, int(emt_quantile_bins))
        Xtr_dm = _apply_quantile_binner(Xtr, emt_bin_edges, int(emt_quantile_bins))
        Xte_dm = _apply_quantile_binner(Xte, emt_bin_edges, int(emt_quantile_bins))

    def _to_dm_input(X_cont: np.ndarray) -> np.ndarray:
        if model_arch == "emt" and emt_bin_edges is not None and int(emt_quantile_bins) > 1:
            return _apply_quantile_binner(X_cont, emt_bin_edges, int(emt_quantile_bins))
        return np.asarray(X_cont, dtype=float)

    Xte_dm_shift1 = _to_dm_input(Xte + 1.0)
    Xte_dm_shift_causal = _to_dm_input(Xte + float(causal_delta))

    # Baselines (on standardized features for fairness).
    feats_tr = Xtr if Ctr is None else np.concatenate([Xtr, Ctr], axis=1)
    feats_te = Xte if Cte is None else np.concatenate([Xte, Cte], axis=1)

    t0 = time.perf_counter()
    ols = fit_ols(feats_tr, ytr, sample_weight=swtr)
    yhat_ols_tr = ols.predict(feats_tr)
    yhat_ols = ols.predict(feats_te)
    t_ols = time.perf_counter() - t0

    t0 = time.perf_counter()
    qg = fit_qgcomp(X_train=Xtr, C_train=Ctr, y_train=ytr, sample_weight=swtr, q=int(q))
    yhat_qg_tr = qg.predict(Xtr, Ctr)
    yhat_qg = qg.predict(Xte, Cte)
    t_qg = time.perf_counter() - t0

    t0 = time.perf_counter()
    wqs = fit_wqs(
        X_train=Xtr,
        C_train=Ctr,
        y_train=ytr,
        sample_weight=swtr,
        q=int(q),
        direction=str(wqs_direction),
    )
    yhat_wqs_tr = wqs.predict(Xtr, Ctr)
    yhat_wqs = wqs.predict(Xte, Cte)
    t_wqs = time.perf_counter() - t0

    # DeepMix
    import torch

    from ..models.imn_regressor import _resolve_device

    dev = _resolve_device(device)

    def _build_model(width: int):
        if model_arch == "imn":
            return DeepMixRegressor(
                p=Xtr_dm.shape[1],
                k=0 if Ctr is None else Ctr.shape[1],
                hidden_dim=int(width),
                exposure_dropout=float(exposure_dropout),
                interactions=bool(interactions),
            )
        return EMTRegressor(
            p=Xtr_dm.shape[1],
            k=0 if Ctr is None else Ctr.shape[1],
            d_model=int(width),
            n_heads=int(tf_n_heads),
            n_layers=int(tf_n_layers),
            ff_mult=float(tf_ff_mult),
            dropout=float(tf_dropout),
            token_bin_count=int(emt_quantile_bins),
            use_vsn=bool(emt_use_vsn),
            vsn_hidden=int(emt_vsn_hidden),
            attention_l1_weight=float(emt_attention_l1),
            gate_l1_weight=float(emt_gate_l1),
            monotonicity_weight=float(emt_monotonicity),
            monotonicity_delta=float(emt_monotonicity_delta),
            use_cnn_stem=bool(emt_use_cnn_stem),
            cnn_kernel_size=int(emt_cnn_kernel_size),
            use_cross_attention=bool(emt_use_cross_attention),
            pairwise_l1_weight=float(emt_pairwise_l1),
            pairwise_topk=int(emt_pairwise_topk),
            pairwise_symmetric_forward=bool(emt_pairwise_symmetric_forward),
            pairwise_symmetry_weight=float(emt_pairwise_symmetry),
            token_dropout_rate=float(emt_token_dropout),
            gate_entropy_weight=float(emt_gate_entropy),
            component_balance_weight=float(emt_component_balance),
            component_balance_target=float(emt_component_balance_target),
            descriptor_matrix=descriptor_matrix,
            interactions=bool(interactions),
        )

    best_params = {
        "hidden_dim": int(hidden_dim),
        "lr": float(lr),
        "batch_size": int(batch_size),
        "weight_decay": float(weight_decay),
    }
    optuna_info: dict[str, object] | None = None

    if tune_optuna:
        try:
            import optuna
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "Optuna tuning requested but optuna is not installed. Install with `pip install optuna`."
            ) from e

        folds = _kfold_indices(Xtr.shape[0], n_folds=int(optuna_cv_folds), seed=int(seed) + 7)
        fold_epochs = int(optuna_epochs) if optuna_epochs is not None else min(int(epochs), 250)

        def _objective(trial: "optuna.Trial") -> float:
            if model_arch == "imn":
                width_choices = [16, 32, 48, 64, 96]
            else:
                width_choices = [w for w in [32, 48, 64, 80, 96, 112, 128] if (w % int(tf_n_heads) == 0)]
                if not width_choices:
                    width_choices = [int(hidden_dim)]
            p_hidden = int(trial.suggest_categorical("hidden_dim", width_choices))
            p_lr = float(trial.suggest_float("lr", 1e-4, 5e-3, log=True))
            p_bs = int(trial.suggest_categorical("batch_size", [64, 128, 256, 512]))
            p_wd = float(trial.suggest_float("weight_decay", 1e-8, 1e-3, log=True))

            fold_mse: list[float] = []
            for fold_i, (trf, vaf) in enumerate(folds):
                Xtr_f_cont, Xva_f_cont = Xtr[trf], Xtr[vaf]
                Xtr_f_dm, Xva_f_dm = Xtr_dm[trf], Xtr_dm[vaf]
                ytr_f, yva_f = ytr[trf], ytr[vaf]
                Ctr_f = None if Ctr is None else Ctr[trf]
                Cva_f = None if Ctr is None else Ctr[vaf]
                swtr_f = None if swtr is None else swtr[trf]
                swva_f = None if swtr is None else swtr[vaf]

                feats_tr_f = Xtr_f_cont if Ctr_f is None else np.concatenate([Xtr_f_cont, Ctr_f], axis=1)
                feats_va_f = Xva_f_cont if Cva_f is None else np.concatenate([Xva_f_cont, Cva_f], axis=1)
                ols_f = fit_ols(feats_tr_f, ytr_f, sample_weight=swtr_f)
                yhat_ols_tr_f = ols_f.predict(feats_tr_f)
                yhat_ols_va_f = ols_f.predict(feats_va_f)

                if deepmix_linear_head:
                    ytr_target_f = ytr_f - yhat_ols_tr_f
                    yva_target_f = yva_f - yhat_ols_va_f
                else:
                    ytr_target_f = ytr_f
                    yva_target_f = yva_f

                model_f = _build_model(int(p_hidden))
                cfg_f = TrainConfig(
                    epochs=int(fold_epochs),
                    lr=float(p_lr),
                    batch_size=int(p_bs),
                    weight_decay=float(p_wd),
                    seed=int(seed) + int(trial.number) * 97 + int(fold_i),
                    device=dev,
                )
                train_deepmix_early_stopping(
                    model_f,
                    X_train=Xtr_f_dm,
                    C_train=Ctr_f,
                    y_train=ytr_target_f,
                    X_val=Xva_f_dm,
                    C_val=Cva_f,
                    y_val=yva_target_f,
                    sample_weight_train=swtr_f,
                    sample_weight_val=swva_f,
                    cfg=cfg_f,
                    patience=int(early_stopping_patience),
                    min_delta=float(early_stopping_min_delta),
                    verbose=False,
                )

                yhat_resid_va = model_f.predict(Xva_f_dm, Cva_f, device=dev)
                yhat_va = yhat_ols_va_f + yhat_resid_va if deepmix_linear_head else yhat_resid_va
                fold_mse.append(
                    _weighted_mse(yva_f, yhat_va, swva_f if optuna_weighted_metric else None)
                )

            return float(np.mean(fold_mse))

        sampler = optuna.samplers.TPESampler(seed=int(seed))
        study = optuna.create_study(direction="minimize", sampler=sampler)
        t0_tune = time.perf_counter()
        study.optimize(
            _objective,
            n_trials=int(optuna_trials),
            timeout=None if optuna_timeout_sec is None else float(optuna_timeout_sec),
            show_progress_bar=False,
        )
        t_tune = time.perf_counter() - t0_tune
        best_params.update(
            {
                "hidden_dim": int(study.best_params["hidden_dim"]),
                "lr": float(study.best_params["lr"]),
                "batch_size": int(study.best_params["batch_size"]),
                "weight_decay": float(study.best_params["weight_decay"]),
            }
        )
        optuna_info = {
            "enabled": True,
            "n_trials": int(len(study.trials)),
            "best_value": float(study.best_value),
            "best_params": {k: (float(v) if isinstance(v, (np.floating, float)) else int(v)) for k, v in study.best_params.items()},
            "cv_folds": int(len(folds)),
            "objective": "weighted_mse" if optuna_weighted_metric else "mse",
            "tuning_time_sec": round(float(t_tune), 3),
        }

    model = _build_model(int(best_params["hidden_dim"]))
    cfg = TrainConfig(
        epochs=int(epochs),
        lr=float(best_params["lr"]),
        batch_size=int(best_params["batch_size"]),
        weight_decay=float(best_params["weight_decay"]),
        seed=int(seed),
        device=dev,
    )

    # Strategy 1: linear head + nonlinear residual model.
    if deepmix_linear_head:
        ytr_target = ytr - yhat_ols_tr
    else:
        ytr_target = ytr

    all_idx = np.arange(Xtr_dm.shape[0], dtype=int)
    if finetune_train_max_n is not None and int(finetune_train_max_n) < Xtr_dm.shape[0]:
        rng_ft = np.random.default_rng(int(seed) + 202)
        ft_pool_idx = np.sort(rng_ft.choice(all_idx, size=int(finetune_train_max_n), replace=False))
    else:
        ft_pool_idx = all_idx

    pretrain_info: dict[str, Any] = {"enabled": False, "mode": pretrain_mode}
    if int(pretrain_epochs) > 0:
        pre_pool_idx = np.setdiff1d(all_idx, ft_pool_idx, assume_unique=False)
        if pre_pool_idx.size == 0:
            pre_pool_idx = all_idx
        pre_loc_tr, pre_loc_va = _split_train_val(pre_pool_idx.shape[0], val_frac=float(val_frac), seed=int(seed) + 303)
        pre_tr_idx = pre_pool_idx[pre_loc_tr]
        pre_va_idx = pre_pool_idx[pre_loc_va]

        Xpre_tr = Xtr_dm[pre_tr_idx]
        Cpre_tr = None if Ctr is None else Ctr[pre_tr_idx]
        swpre_tr = None if swtr is None else swtr[pre_tr_idx]
        ypre_tr = ytr_target[pre_tr_idx]
        Xpre_va = Xtr_dm[pre_va_idx] if pre_va_idx.size else None
        Cpre_va = None if (Ctr is None or pre_va_idx.size == 0) else Ctr[pre_va_idx]
        swpre_va = None if (swtr is None or pre_va_idx.size == 0) else swtr[pre_va_idx]
        ypre_va = ytr_target[pre_va_idx] if pre_va_idx.size else None

        cfg_pre = TrainConfig(
            epochs=int(pretrain_epochs),
            lr=float(pretrain_lr if pretrain_lr is not None else best_params["lr"]),
            batch_size=int(best_params["batch_size"]),
            weight_decay=float(pretrain_weight_decay if pretrain_weight_decay is not None else best_params["weight_decay"]),
            seed=int(seed) + 404,
            device=dev,
        )
        t0_pre = time.perf_counter()
        pre_hist = train_deepmix_early_stopping(
            model,
            X_train=Xpre_tr,
            C_train=Cpre_tr,
            y_train=ypre_tr,
            X_val=Xpre_va,
            C_val=Cpre_va,
            y_val=ypre_va,
            sample_weight_train=swpre_tr,
            sample_weight_val=swpre_va,
            cfg=cfg_pre,
            patience=int(early_stopping_patience),
            min_delta=float(early_stopping_min_delta),
            verbose=False,
        )
        pretrain_info = {
            "enabled": True,
            "mode": pretrain_mode,
            "epochs": int(pretrain_epochs),
            "train_pool_n": int(pre_pool_idx.size),
            "best_epoch": int(pre_hist["best_epoch"]),
            "best_metric": float(pre_hist["best_metric"]),
            "stopped_epoch": int(pre_hist["stopped_epoch"]),
            "train_time_sec": round(float(time.perf_counter() - t0_pre), 3),
            "finetune_pool_n": int(ft_pool_idx.size),
        }

    ft_loc_tr, ft_loc_va = _split_train_val(ft_pool_idx.shape[0], val_frac=float(val_frac), seed=int(seed) + 101)
    tr2_idx = ft_pool_idx[ft_loc_tr]
    val_idx = ft_pool_idx[ft_loc_va]
    Xtr2 = Xtr_dm[tr2_idx]
    Ctr2 = None if Ctr is None else Ctr[tr2_idx]
    swtr2 = None if swtr is None else swtr[tr2_idx]
    ytr2_target = ytr_target[tr2_idx]
    Xva = Xtr_dm[val_idx] if val_idx.size else None
    Cva = None if (Ctr is None or val_idx.size == 0) else Ctr[val_idx]
    swva = None if (swtr is None or val_idx.size == 0) else swtr[val_idx]
    yva_target = ytr_target[val_idx] if val_idx.size else None

    probe_info: dict[str, Any] = {"enabled": False}
    if pretrain_info.get("enabled") and pretrain_mode == "repr_probe" and int(pretrain_probe_epochs) > 0:
        ok_probe = _set_emt_probe_trainable(model)
        if ok_probe:
            cfg_probe = TrainConfig(
                epochs=int(pretrain_probe_epochs),
                lr=float(pretrain_probe_lr if pretrain_probe_lr is not None else best_params["lr"]),
                batch_size=int(best_params["batch_size"]),
                weight_decay=float(best_params["weight_decay"]),
                seed=int(seed) + 505,
                device=dev,
            )
            t0_probe = time.perf_counter()
            probe_hist = train_deepmix_early_stopping(
                model,
                X_train=Xtr2,
                C_train=Ctr2,
                y_train=ytr2_target,
                X_val=Xva,
                C_val=Cva,
                y_val=yva_target,
                sample_weight_train=swtr2,
                sample_weight_val=swva,
                cfg=cfg_probe,
                patience=int(early_stopping_patience),
                min_delta=float(early_stopping_min_delta),
                verbose=False,
            )
            probe_info = {
                "enabled": True,
                "epochs": int(pretrain_probe_epochs),
                "best_epoch": int(probe_hist["best_epoch"]),
                "best_metric": float(probe_hist["best_metric"]),
                "stopped_epoch": int(probe_hist["stopped_epoch"]),
                "train_time_sec": round(float(time.perf_counter() - t0_probe), 3),
                "lr": float(cfg_probe.lr),
            }
        else:
            probe_info = {
                "enabled": False,
                "note": "repr_probe requested but current architecture is not EMT",
            }
        _set_all_trainable(model)

    t0 = time.perf_counter()
    train_info = train_deepmix_early_stopping(
        model,
        X_train=Xtr2,
        C_train=Ctr2,
        y_train=ytr2_target,
        X_val=Xva,
        C_val=Cva,
        y_val=yva_target,
        sample_weight_train=swtr2,
        sample_weight_val=swva,
        cfg=cfg,
        patience=int(early_stopping_patience),
        min_delta=float(early_stopping_min_delta),
        verbose=False,
    )
    t_dm = time.perf_counter() - t0

    yhat_dm_resid = model.predict(Xte_dm, Cte, device=dev)
    yhat_dm = yhat_ols + yhat_dm_resid if deepmix_linear_head else yhat_dm_resid
    yhat_dm_resid_tr = model.predict(Xtr_dm, Ctr, device=dev)
    yhat_dm_tr = yhat_ols_tr + yhat_dm_resid_tr if deepmix_linear_head else yhat_dm_resid_tr

    yhat_bkmr: np.ndarray | None = None
    t_bkmr = 0.0
    bkmr_info: dict[str, Any] = {"enabled": bool(bkmr_baseline)}
    if bkmr_baseline:
        t0 = time.perf_counter()
        try:
            yhat_bkmr = _fit_predict_bkmr_r(
                Xtr=Xtr,
                ytr=ytr,
                Xte=Xte,
                Ctr=Ctr,
                Cte=Cte,
                iter_n=int(bkmr_iter),
                train_max_n=int(bkmr_train_max_n),
                sel_start=(None if bkmr_sel_start is None else int(bkmr_sel_start)),
                sel_step=int(bkmr_sel_step),
                seed=int(seed),
                rscript_bin=str(bkmr_rscript_bin),
            )
            t_bkmr = time.perf_counter() - t0
            bkmr_info.update(
                {
                    "enabled": True,
                    "iter": int(bkmr_iter),
                    "train_max_n": int(bkmr_train_max_n),
                    "sel_start": (None if bkmr_sel_start is None else int(bkmr_sel_start)),
                    "sel_step": int(bkmr_sel_step),
                    "train_time_sec": round(float(t_bkmr), 3),
                }
            )
        except Exception as e:
            bkmr_info = {"enabled": False, "error": str(e)}

    yhat_bqmr: np.ndarray | None = None
    t_bqmr = 0.0
    bqmr_info: dict[str, Any] = {"enabled": bool(bqmr_proxy), "type": "quantile_regression_proxy"}
    if bqmr_proxy:
        t0 = time.perf_counter()
        try:
            yhat_bqmr = _fit_predict_bqmr_proxy(
                Xtr=Xtr,
                ytr=ytr,
                Xte=Xte,
                Ctr=Ctr,
                Cte=Cte,
                q_bins=int(q),
                quantile=float(bqmr_quantile),
            )
            t_bqmr = time.perf_counter() - t0
            bqmr_info.update(
                {
                    "enabled": True,
                    "quantile": float(bqmr_quantile),
                    "train_time_sec": round(float(t_bqmr), 3),
                }
            )
        except Exception as e:
            bqmr_info = {"enabled": False, "error": str(e), "type": "quantile_regression_proxy"}

    yhat_bqmr_bayes: np.ndarray | None = None
    t_bqmr_bayes = 0.0
    bqmr_bayes_info: dict[str, Any] = {"enabled": bool(bqmr_bayes), "type": "bayesian_quantile_regression"}
    if bqmr_bayes:
        t0 = time.perf_counter()
        try:
            yhat_bqmr_bayes = _fit_predict_bqmr_bayesqr_r(
                Xtr=Xtr,
                ytr=ytr,
                Xte=Xte,
                Ctr=Ctr,
                Cte=Cte,
                q_bins=int(q),
                quantile=float(bqmr_quantile),
                ndraw=int(bqmr_bayes_ndraw),
                keep=int(bqmr_bayes_keep),
                seed=int(seed),
                rscript_bin=str(bqmr_bayes_rscript_bin),
            )
            t_bqmr_bayes = time.perf_counter() - t0
            bqmr_bayes_info.update(
                {
                    "enabled": True,
                    "quantile": float(bqmr_quantile),
                    "ndraw": int(bqmr_bayes_ndraw),
                    "keep": int(bqmr_bayes_keep),
                    "train_time_sec": round(float(t_bqmr_bayes), 3),
                }
            )
        except Exception as e:
            bqmr_bayes_info = {"enabled": False, "error": str(e), "type": "bayesian_quantile_regression"}

    ml_baselines: dict[str, Any] = {"enabled": bool(include_ml_baselines)}
    yhat_rf_tr: np.ndarray | None = None
    yhat_hgb_tr: np.ndarray | None = None
    yhat_rf: np.ndarray | None = None
    yhat_hgb: np.ndarray | None = None
    t_rf = 0.0
    t_hgb = 0.0
    if include_ml_baselines:
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
            from sklearn.inspection import permutation_importance
        except ModuleNotFoundError as e:
            ml_baselines["error"] = f"scikit-learn import failed: {e}"
        else:
            rf = RandomForestRegressor(
                n_estimators=int(rf_n_estimators),
                max_depth=None if rf_max_depth is None else int(rf_max_depth),
                min_samples_leaf=int(rf_min_samples_leaf),
                random_state=int(seed),
                n_jobs=-1,
            )
            t0 = time.perf_counter()
            rf.fit(feats_tr, ytr, sample_weight=swtr)
            yhat_rf_tr = rf.predict(feats_tr).astype(float)
            yhat_rf = rf.predict(feats_te).astype(float)
            t_rf = time.perf_counter() - t0
            ml_baselines["random_forest"] = {
                "n_estimators": int(rf_n_estimators),
                "max_depth": (None if rf_max_depth is None else int(rf_max_depth)),
                "min_samples_leaf": int(rf_min_samples_leaf),
                "train_time_sec": round(float(t_rf), 3),
            }

            perm = permutation_importance(
                rf,
                feats_te,
                yte,
                n_repeats=int(rf_perm_repeats),
                random_state=int(seed),
                scoring="neg_mean_squared_error",
                n_jobs=-1,
            )
            rf_perm_rows = [
                {
                    "feature": exposures[i],
                    "importance_mean": float(perm.importances_mean[i]),
                    "importance_std": float(perm.importances_std[i]),
                }
                for i in range(len(exposures))
            ]
            rf_perm_rows = sorted(rf_perm_rows, key=lambda r: -abs(r["importance_mean"]))
            ml_baselines["rf_permutation_importance"] = rf_perm_rows

            if include_shap:
                try:
                    import shap
                except ModuleNotFoundError:
                    ml_baselines["rf_shap_error"] = "shap is not installed"
                else:
                    n_shap = min(int(shap_max_samples), feats_te.shape[0])
                    feats_shap = feats_te[:n_shap]
                    explainer = shap.TreeExplainer(rf)
                    sv = explainer.shap_values(feats_shap)
                    sv_arr = np.asarray(sv, dtype=float)
                    mean_abs = np.mean(np.abs(sv_arr), axis=0)
                    shap_rows = [
                        {"feature": exposures[i], "mean_abs_shap": float(mean_abs[i])}
                        for i in range(len(exposures))
                    ]
                    shap_rows = sorted(shap_rows, key=lambda r: -r["mean_abs_shap"])
                    ml_baselines["rf_shap_exposure_importance"] = shap_rows

            hgb = HistGradientBoostingRegressor(
                learning_rate=0.05,
                max_depth=6 if rf_max_depth is None else int(rf_max_depth),
                max_iter=300,
                random_state=int(seed),
            )
            t0 = time.perf_counter()
            hgb.fit(feats_tr, ytr, sample_weight=swtr)
            yhat_hgb_tr = hgb.predict(feats_tr).astype(float)
            yhat_hgb = hgb.predict(feats_te).astype(float)
            t_hgb = time.perf_counter() - t0
            ml_baselines["hist_gbm"] = {
                "max_iter": 300,
                "max_depth": (6 if rf_max_depth is None else int(rf_max_depth)),
                "learning_rate": 0.05,
                "train_time_sec": round(float(t_hgb), 3),
            }

    # OLS exposure coefficients (used for linear-head total gradient decomposition).
    beta_ols = ols.coef[: Xtr.shape[1]].copy()

    # NOTE: Torch MPS autograd can yield NaN/unstable gradients for interpretability
    # workloads (even when predictions are finite). Prefer CPU for gradients.
    explain_device = "cpu" if dev == "mps" else dev
    if explain_device != dev:
        model.to(explain_device)
    mean_grads = _deepmix_mean_grads(model, X=Xte_dm, C=Cte, device=explain_device)
    if deepmix_linear_head:
        # Total gradient of final prediction = linear head + residual network.
        mean_grads = mean_grads + beta_ols
    if not np.all(np.isfinite(mean_grads)):
        explain_device = "cpu"
        model.to(explain_device)
        mean_grads = _deepmix_mean_grads(model, X=Xte_dm, C=Cte, device=explain_device)
        if deepmix_linear_head:
            mean_grads = mean_grads + beta_ols
    w_dm_abs = np.abs(mean_grads)
    w_dm_abs = w_dm_abs / float(w_dm_abs.sum()) if float(w_dm_abs.sum()) > 0 else np.zeros_like(w_dm_abs)
    w_dm_pos = np.clip(mean_grads, a_min=0.0, a_max=None)
    w_dm_pos = w_dm_pos / float(w_dm_pos.sum()) if float(w_dm_pos.sum()) > 0 else np.zeros_like(w_dm_pos)
    w_dm_neg = np.clip(-mean_grads, a_min=0.0, a_max=None)
    w_dm_neg = w_dm_neg / float(w_dm_neg.sum()) if float(w_dm_neg.sum()) > 0 else np.zeros_like(w_dm_neg)

    # OLS weights: normalized positive part of betas (exposures only).
    w_ols_abs = np.abs(beta_ols)
    w_ols_abs = w_ols_abs / float(w_ols_abs.sum()) if float(w_ols_abs.sum()) > 0 else np.zeros_like(w_ols_abs)
    w_ols_pos = np.clip(beta_ols, a_min=0.0, a_max=None)
    w_ols_pos = w_ols_pos / float(w_ols_pos.sum()) if float(w_ols_pos.sum()) > 0 else np.zeros_like(w_ols_pos)
    w_ols_neg = np.clip(-beta_ols, a_min=0.0, a_max=None)
    w_ols_neg = w_ols_neg / float(w_ols_neg.sum()) if float(w_ols_neg.sum()) > 0 else np.zeros_like(w_ols_neg)

    beta_qg = qg.beta_exposures.copy()
    w_qg_abs = np.abs(beta_qg)
    w_qg_abs = w_qg_abs / float(w_qg_abs.sum()) if float(w_qg_abs.sum()) > 0 else np.zeros_like(w_qg_abs)
    w_qg_pos = np.clip(beta_qg, a_min=0.0, a_max=None)
    w_qg_pos = w_qg_pos / float(w_qg_pos.sum()) if float(w_qg_pos.sum()) > 0 else np.zeros_like(w_qg_pos)
    w_qg_neg = np.clip(-beta_qg, a_min=0.0, a_max=None)
    w_qg_neg = w_qg_neg / float(w_qg_neg.sum()) if float(w_qg_neg.sum()) > 0 else np.zeros_like(w_qg_neg)
    token_eff_mean = None
    if hasattr(model, "token_effect_mean"):
        X_t = torch.as_tensor(np.asarray(Xte_dm, dtype=np.float32), device=model.bias.device)
        C_t = None if Cte is None else torch.as_tensor(np.asarray(Cte, dtype=np.float32), device=model.bias.device)
        token_eff_mean = model.token_effect_mean(X_t, C_t).detach().cpu().numpy().astype(float)

    # Interactions: top attention pairs if enabled.
    top_pairs: list[dict[str, object]] = []
    interaction_source = "none"
    if interactions and model.interaction_module is not None:
        X_t = torch.as_tensor(np.asarray(Xte_dm, dtype=np.float32), device=model.bias.device)
        attn_mean = model.interaction_module.attention_mean(X_t).detach().cpu().numpy()
        p = Xtr.shape[1]
        pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
        w = np.array([attn_mean[i, j] for i, j in pairs], dtype=float)
        w_sum = float(np.sum(np.abs(w)))
        order = np.argsort(-w)
        for idx2 in order[: min(20, len(order))]:
            i, j = pairs[int(idx2)]
            ww = float(w[int(idx2)])
            top_pairs.append(
                {
                    "pair": [exposures[i], exposures[j]],
                    "weight": ww,
                    "share_pct": (0.0 if w_sum <= 0.0 else 100.0 * abs(ww) / w_sum),
                }
            )
        interaction_source = "pairwise_attention_module"
    elif interactions and hasattr(model, "attention_mean"):
        X_t = torch.as_tensor(np.asarray(Xte_dm, dtype=np.float32), device=model.bias.device)
        attn_rollout = model.attention_mean(X_t).detach().cpu().numpy()
        p = Xtr.shape[1]
        pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
        w = np.array([attn_rollout[i, j] for i, j in pairs], dtype=float)
        w_sum = float(np.sum(np.abs(w)))
        order = np.argsort(-w)
        for idx2 in order[: min(20, len(order))]:
            i, j = pairs[int(idx2)]
            ww = float(w[int(idx2)])
            top_pairs.append(
                {
                    "pair": [exposures[i], exposures[j]],
                    "weight": ww,
                    "share_pct": (0.0 if w_sum <= 0.0 else 100.0 * abs(ww) / w_sum),
                }
            )
        interaction_source = "transformer_attention_rollout"

    interaction_surfaces = (
        _build_interaction_surfaces(
            model=model,
            X_ref=Xte,
            C_ref=Cte,
            exposures=exposures,
            top_pairs=top_pairs,
            device=explain_device,
            grid_size=int(interaction_surface_grid),
            max_pairs=int(interaction_surface_topk),
            deepmix_linear_head=bool(deepmix_linear_head),
            ols=ols,
            x_model_transform=(_to_dm_input if model_arch == "emt" and int(emt_quantile_bins) > 1 else None),
        )
        if bool(interaction_surface)
        else []
    )

    dose_response_curves = (
        _build_univariate_dose_response_curves(
            model=model,
            X_ref=Xte,
            C_ref=Cte,
            exposures=exposures,
            device=explain_device,
            grid_size=int(dose_response_grid),
            deepmix_linear_head=bool(deepmix_linear_head),
            ols=ols,
            x_model_transform=(_to_dm_input if model_arch == "emt" and int(emt_quantile_bins) > 1 else None),
        )
        if bool(dose_response)
        else []
    )

    deepmix_shap_report: dict[str, Any] = {"enabled": False}
    if bool(include_shap):
        deepmix_shap_report = _compute_deepmix_shap(
            model=model,
            Xtr=Xtr,
            Xte=Xte,
            Ctr=Ctr,
            Cte=Cte,
            yte=yte,
            exposures=exposures,
            confounders=confounders,
            ols=ols,
            deepmix_linear_head=bool(deepmix_linear_head),
            x_model_transform=_to_dm_input,
            can_use_gradient=(not (model_arch == "emt" and int(emt_quantile_bins) > 1)),
            method=str(deepmix_shap_method),
            max_samples=int(shap_max_samples),
            background_samples=int(shap_background_samples),
            kernel_nsamples=int(shap_kernel_nsamples),
            seed=int(seed),
            device=explain_device,
        )

    deepmix_shap_absnorm: dict[str, float] = {}
    if deepmix_shap_report.get("enabled"):
        exp_rows = deepmix_shap_report.get("exposure_mean_abs", [])
        for r in exp_rows:
            deepmix_shap_absnorm[str(r.get("exposure"))] = float(r.get("share_pct", 0.0)) / 100.0

    importance_perm_report: dict[str, Any] = {"enabled": False}
    if bool(importance_permutation):
        try:
            importance_perm_report = _deepmix_permutation_importance(
                model=model,
                Xte_cont=Xte,
                Cte=Cte,
                yte=yte,
                yhat_base=np.asarray(yhat_dm, dtype=float),
                exposures=exposures,
                ols=ols,
                deepmix_linear_head=bool(deepmix_linear_head),
                x_to_dm=_to_dm_input,
                device=explain_device,
                repeats=int(importance_permutation_repeats),
                alpha=float(importance_alpha),
                seed=int(seed) + 2601,
            )
        except Exception as e:
            importance_perm_report = {"enabled": False, "error": str(e)}

    uncertainty: dict[str, Any] = {"enabled": False}
    mc_dropout_p = float(exposure_dropout if model_arch == "imn" else tf_dropout)
    if mc_dropout_p > 0.0 and int(mc_dropout_samples) > 0:
        mean_mc, std_mc, lo_mc, hi_mc = _deepmix_predict_mc_dropout(
            model,
            X=Xte_dm,
            C=Cte,
            device=dev,
            n_samples=int(mc_dropout_samples),
        )
        if deepmix_linear_head:
            mean_mc = mean_mc + yhat_ols
            lo_mc = lo_mc + yhat_ols
            hi_mc = hi_mc + yhat_ols
        coverage = float(np.mean((yte >= lo_mc) & (yte <= hi_mc)))
        width = float(np.mean(hi_mc - lo_mc))
        uncertainty = {
            "enabled": True,
            "method": "mc_dropout",
            "mc_samples": int(mc_dropout_samples),
            "dropout": float(mc_dropout_p),
            "note": (
                "With deepmix_linear_head=true, uncertainty reflects stochastic nonlinear residual only "
                "(linear OLS head is deterministic)."
            ),
            "pred_std_mean": float(np.mean(std_mc)),
            "pred_std_median": float(np.median(std_mc)),
            "ci95_coverage": coverage,
            "ci95_avg_width": width,
            "summary_first10": [
                {
                    "y_true": float(yte[i]),
                    "y_mean": float(mean_mc[i]),
                    "y_lo95": float(lo_mc[i]),
                    "y_hi95": float(hi_mc[i]),
                }
                for i in range(min(10, len(yte)))
            ],
        }

    mse_dm = _mse(yte, yhat_dm)
    mse_ols = _mse(yte, yhat_ols)
    mse_qg = _mse(yte, yhat_qg)
    mse_wqs = _mse(yte, yhat_wqs)
    mse_bkmr = _mse(yte, yhat_bkmr) if yhat_bkmr is not None else None
    mse_bqmr = _mse(yte, yhat_bqmr) if yhat_bqmr is not None else None
    mse_bqmr_bayes = _mse(yte, yhat_bqmr_bayes) if yhat_bqmr_bayes is not None else None
    mse_rf = _mse(yte, yhat_rf) if yhat_rf is not None else None
    mse_hgb = _mse(yte, yhat_hgb) if yhat_hgb is not None else None
    mse_dm_w = _weighted_mse(yte, yhat_dm, swte) if swte is not None else None
    mse_ols_w = _weighted_mse(yte, yhat_ols, swte) if swte is not None else None
    mse_qg_w = _weighted_mse(yte, yhat_qg, swte) if swte is not None else None
    mse_wqs_w = _weighted_mse(yte, yhat_wqs, swte) if swte is not None else None
    mse_bkmr_w = _weighted_mse(yte, yhat_bkmr, swte) if (swte is not None and yhat_bkmr is not None) else None
    mse_bqmr_w = _weighted_mse(yte, yhat_bqmr, swte) if (swte is not None and yhat_bqmr is not None) else None
    mse_bqmr_bayes_w = (
        _weighted_mse(yte, yhat_bqmr_bayes, swte) if (swte is not None and yhat_bqmr_bayes is not None) else None
    )
    mse_rf_w = _weighted_mse(yte, yhat_rf, swte) if (swte is not None and yhat_rf is not None) else None
    mse_hgb_w = _weighted_mse(yte, yhat_hgb, swte) if (swte is not None and yhat_hgb is not None) else None

    robustness_missing: dict[str, Any] = {"enabled": False}
    if bool(missing_robustness):
        robustness_missing = _evaluate_missing_robustness(
            Xte=Xte,
            Xtr=Xtr,
            Cte=Cte,
            yte=yte,
            rates=list(missing_rates),
            repeats=int(missing_repeats),
            seed=int(seed) + 1701,
            ols=ols,
            qg=qg,
            wqs=wqs,
            model=model,
            device=explain_device,
            deepmix_linear_head=bool(deepmix_linear_head),
            x_to_dm=_to_dm_input,
            clean_mse={
                "deepmix": float(mse_dm),
                "ols": float(mse_ols),
                "qgcomp": float(mse_qg),
                "wqs": float(mse_wqs),
            },
        )

    robustness_noise: dict[str, Any] = {"enabled": False}
    if bool(noise_robustness):
        robustness_noise = _evaluate_noise_robustness(
            Xte=Xte,
            Cte=Cte,
            yte=yte,
            sigmas=list(noise_sigmas),
            repeats=int(noise_repeats),
            seed=int(seed) + 1801,
            ols=ols,
            qg=qg,
            wqs=wqs,
            model=model,
            device=explain_device,
            deepmix_linear_head=bool(deepmix_linear_head),
            x_to_dm=_to_dm_input,
            clean_mse={
                "deepmix": float(mse_dm),
                "ols": float(mse_ols),
                "qgcomp": float(mse_qg),
                "wqs": float(mse_wqs),
            },
        )

    fairness_report: dict[str, Any] = {"enabled": False}
    if bool(fairness_eval):
        pred_map: dict[str, np.ndarray] = {
            "deepmix": np.asarray(yhat_dm, dtype=float),
            "ols": np.asarray(yhat_ols, dtype=float),
            "qgcomp": np.asarray(yhat_qg, dtype=float),
            "wqs": np.asarray(yhat_wqs, dtype=float),
        }
        pred_map_train: dict[str, np.ndarray] = {
            "deepmix": np.asarray(yhat_dm_tr, dtype=float),
            "ols": np.asarray(yhat_ols_tr, dtype=float),
            "qgcomp": np.asarray(yhat_qg_tr, dtype=float),
            "wqs": np.asarray(yhat_wqs_tr, dtype=float),
        }
        if yhat_bkmr is not None:
            pred_map["bkmr"] = np.asarray(yhat_bkmr, dtype=float)
        if yhat_bqmr is not None:
            pred_map["bqmr_proxy"] = np.asarray(yhat_bqmr, dtype=float)
        if yhat_bqmr_bayes is not None:
            pred_map["bqmr_bayes"] = np.asarray(yhat_bqmr_bayes, dtype=float)
        if yhat_rf is not None:
            pred_map["random_forest"] = np.asarray(yhat_rf, dtype=float)
        if yhat_rf_tr is not None:
            pred_map_train["random_forest"] = np.asarray(yhat_rf_tr, dtype=float)
        if yhat_hgb is not None:
            pred_map["hist_gbm"] = np.asarray(yhat_hgb, dtype=float)
        if yhat_hgb_tr is not None:
            pred_map_train["hist_gbm"] = np.asarray(yhat_hgb_tr, dtype=float)

        if fair_te is not None and fair_te.shape[1] > 0:
            sensitive_df = fair_te.copy()
        elif Cte is not None and confounders_effective:
            c_arr = np.asarray(Cte, dtype=float)
            c_names = (
                [str(c) for c in confounders_effective]
                if len(confounders_effective) == int(c_arr.shape[1])
                else [f"conf_{i:02d}" for i in range(int(c_arr.shape[1]))]
            )
            sensitive_df = pd.DataFrame(c_arr, columns=c_names)
        else:
            sensitive_df = pd.DataFrame()

        fairness_report = _evaluate_fairness_binary(
            y_true=yte,
            pred_by_model=pred_map,
            sensitive_df=sensitive_df,
            label_quantile=float(fairness_label_quantile),
            positive_above=bool(fairness_positive_above),
            min_group_n=int(fairness_min_group_n),
            y_true_train=ytr,
            pred_by_model_train=pred_map_train,
            sensitive_df_train=fair_tr,
            mitigation=str(fairness_mitigation),
            mitigation_models=(
                None if not fairness_mitigation_models else [str(c) for c in fairness_mitigation_models]
            ),
            mitigation_grid_size=int(fairness_mitigation_grid_size),
            mitigation_max_iters=int(fairness_mitigation_max_iters),
            mitigation_error_weight=float(fairness_mitigation_error_weight),
            mitigation_dpd_weight=float(fairness_mitigation_dpd_weight),
            mitigation_eod_weight=float(fairness_mitigation_eod_weight),
        )

    deepmix_metric_obj: dict[str, Any] = {"mse_test": mse_dm, "train_time_sec": round(float(t_dm), 3)}
    ols_metric_obj: dict[str, Any] = {"mse_test": mse_ols, "train_time_sec": round(float(t_ols), 3)}
    qg_metric_obj: dict[str, Any] = {"mse_test": mse_qg, "train_time_sec": round(float(t_qg), 3)}
    wqs_metric_obj: dict[str, Any] = {
        "mse_test": mse_wqs,
        "train_time_sec": round(float(t_wqs), 3),
        "direction": str(wqs.direction),
    }
    rf_metric_obj: dict[str, Any] | None = None
    hgb_metric_obj: dict[str, Any] | None = None
    bkmr_metric_obj: dict[str, Any] | None = None
    bqmr_metric_obj: dict[str, Any] | None = None
    bqmr_bayes_metric_obj: dict[str, Any] | None = None
    if yhat_bkmr is not None:
        bkmr_metric_obj = {"mse_test": float(mse_bkmr), "train_time_sec": round(float(t_bkmr), 3)}
    if yhat_bqmr is not None:
        bqmr_metric_obj = {"mse_test": float(mse_bqmr), "train_time_sec": round(float(t_bqmr), 3)}
    if yhat_bqmr_bayes is not None:
        bqmr_bayes_metric_obj = {"mse_test": float(mse_bqmr_bayes), "train_time_sec": round(float(t_bqmr_bayes), 3)}
    if yhat_rf is not None:
        rf_metric_obj = {"mse_test": float(mse_rf), "train_time_sec": round(float(t_rf), 3)}
    if yhat_hgb is not None:
        hgb_metric_obj = {"mse_test": float(mse_hgb), "train_time_sec": round(float(t_hgb), 3)}
    if mse_dm_w is not None:
        deepmix_metric_obj["mse_test_weighted"] = float(mse_dm_w)
        ols_metric_obj["mse_test_weighted"] = float(mse_ols_w)
        qg_metric_obj["mse_test_weighted"] = float(mse_qg_w)
        wqs_metric_obj["mse_test_weighted"] = float(mse_wqs_w)
        if bkmr_metric_obj is not None and mse_bkmr_w is not None:
            bkmr_metric_obj["mse_test_weighted"] = float(mse_bkmr_w)
        if bqmr_metric_obj is not None and mse_bqmr_w is not None:
            bqmr_metric_obj["mse_test_weighted"] = float(mse_bqmr_w)
        if bqmr_bayes_metric_obj is not None and mse_bqmr_bayes_w is not None:
            bqmr_bayes_metric_obj["mse_test_weighted"] = float(mse_bqmr_bayes_w)
        if rf_metric_obj is not None and mse_rf_w is not None:
            rf_metric_obj["mse_test_weighted"] = float(mse_rf_w)
        if hgb_metric_obj is not None and mse_hgb_w is not None:
            hgb_metric_obj["mse_test_weighted"] = float(mse_hgb_w)

    perm_row_by_exposure: dict[str, dict[str, Any]] = {}
    if bool(importance_perm_report.get("enabled")):
        for r in importance_perm_report.get("rows", []):
            if isinstance(r, dict) and "exposure" in r:
                perm_row_by_exposure[str(r["exposure"])] = r

    report: dict[str, Any] = {
        "data": {
            "path": str(Path(data_path)),
            "n_raw": n0,
            "n_used": n1,
            "n_train": int(Xtr.shape[0]),
            "n_test": int(Xte.shape[0]),
            "dropped_na": int(n0 - n1),
            "sample_weight_col": sample_weight_col,
            "descriptor_path": (None if chemical_descriptor_path is None else str(Path(chemical_descriptor_path))),
            "descriptor_dim": int(0 if descriptor_matrix is None else descriptor_matrix.shape[1]),
        },
        "missing": missing_info,
        "spec": {
            "outcome": outcome,
            "exposures": exposures,
            "confounders": confounders,
            "confounders_effective": confounders_effective,
            "interactions": bool(interactions),
            "standardize": bool(standardize),
            "test_frac": float(test_frac),
            "seed": int(seed),
            "epochs": int(epochs),
            "hidden_dim": int(hidden_dim),
            "weight_decay": float(weight_decay),
            "model_arch": model_arch,
            "exposure_dropout": float(exposure_dropout),
            "mc_dropout_samples": int(mc_dropout_samples),
            "tf_n_heads": int(tf_n_heads),
            "tf_n_layers": int(tf_n_layers),
            "tf_ff_mult": float(tf_ff_mult),
            "tf_dropout": float(tf_dropout),
            "emt_quantile_bins": int(emt_quantile_bins),
            "emt_use_vsn": bool(emt_use_vsn),
            "emt_vsn_hidden": int(emt_vsn_hidden),
            "emt_attention_l1": float(emt_attention_l1),
            "emt_gate_l1": float(emt_gate_l1),
            "emt_monotonicity": float(emt_monotonicity),
            "emt_monotonicity_delta": float(emt_monotonicity_delta),
            "emt_use_cnn_stem": bool(emt_use_cnn_stem),
            "emt_cnn_kernel_size": int(emt_cnn_kernel_size),
            "emt_use_cross_attention": bool(emt_use_cross_attention),
            "emt_pairwise_l1": float(emt_pairwise_l1),
            "emt_pairwise_topk": int(emt_pairwise_topk),
            "emt_pairwise_symmetric_forward": bool(emt_pairwise_symmetric_forward),
            "emt_pairwise_symmetry": float(emt_pairwise_symmetry),
            "emt_token_dropout": float(emt_token_dropout),
            "emt_gate_entropy": float(emt_gate_entropy),
            "emt_component_balance": float(emt_component_balance),
            "emt_component_balance_target": float(emt_component_balance_target),
            "descriptor_id_col": str(descriptor_id_col),
            "descriptor_cols": (None if descriptor_cols is None else list(descriptor_cols)),
            "descriptor_feature_names": descriptor_feature_names,
            "deepmix_linear_head": bool(deepmix_linear_head),
            "val_frac": float(val_frac),
            "early_stopping_patience": int(early_stopping_patience),
            "early_stopping_min_delta": float(early_stopping_min_delta),
            "tune_optuna": bool(tune_optuna),
            "optuna_trials": int(optuna_trials),
            "optuna_cv_folds": int(optuna_cv_folds),
            "optuna_timeout_sec": (None if optuna_timeout_sec is None else float(optuna_timeout_sec)),
            "optuna_epochs": (None if optuna_epochs is None else int(optuna_epochs)),
            "optuna_weighted_metric": bool(optuna_weighted_metric),
            "wqs_direction": str(wqs_direction),
            "sample_weight_clip_tail": float(sample_weight_clip_tail),
            "exposure_winsorize_tail": float(exposure_winsorize_tail),
            "exposure_log1p": bool(exposure_log1p),
            "missing_strategy": str(missing_strategy),
            "include_ml_baselines": bool(include_ml_baselines),
            "rf_n_estimators": int(rf_n_estimators),
            "rf_max_depth": (None if rf_max_depth is None else int(rf_max_depth)),
            "rf_min_samples_leaf": int(rf_min_samples_leaf),
            "rf_perm_repeats": int(rf_perm_repeats),
            "include_shap": bool(include_shap),
            "shap_max_samples": int(shap_max_samples),
            "shap_background_samples": int(shap_background_samples),
            "shap_kernel_nsamples": int(shap_kernel_nsamples),
            "deepmix_shap_method": str(deepmix_shap_method),
            "importance_permutation": bool(importance_permutation),
            "importance_permutation_repeats": int(importance_permutation_repeats),
            "importance_alpha": float(importance_alpha),
            "dose_response": bool(dose_response),
            "dose_response_grid": int(dose_response_grid),
            "interaction_surface": bool(interaction_surface),
            "interaction_surface_grid": int(interaction_surface_grid),
            "interaction_surface_topk": int(interaction_surface_topk),
            "bkmr_baseline": bool(bkmr_baseline),
            "bkmr_iter": int(bkmr_iter),
            "bkmr_train_max_n": int(bkmr_train_max_n),
            "bkmr_sel_start": (None if bkmr_sel_start is None else int(bkmr_sel_start)),
            "bkmr_sel_step": int(bkmr_sel_step),
            "bqmr_proxy": bool(bqmr_proxy),
            "bqmr_quantile": float(bqmr_quantile),
            "bqmr_bayes": bool(bqmr_bayes),
            "bqmr_bayes_ndraw": int(bqmr_bayes_ndraw),
            "bqmr_bayes_keep": int(bqmr_bayes_keep),
            "missing_robustness": bool(missing_robustness),
            "missing_rates": [float(x) for x in missing_rates],
            "missing_repeats": int(missing_repeats),
            "noise_robustness": bool(noise_robustness),
            "noise_sigmas": [float(x) for x in noise_sigmas],
            "noise_repeats": int(noise_repeats),
            "fairness_eval": bool(fairness_eval),
            "fairness_sensitive_cols": [str(c) for c in fairness_sensitive_cols],
            "fairness_label_quantile": float(fairness_label_quantile),
            "fairness_positive_above": bool(fairness_positive_above),
            "fairness_min_group_n": int(fairness_min_group_n),
            "fairness_mitigation": str(fairness_mitigation),
            "fairness_mitigation_models": [str(c) for c in fairness_mitigation_models],
            "fairness_mitigation_grid_size": int(fairness_mitigation_grid_size),
            "fairness_mitigation_max_iters": int(fairness_mitigation_max_iters),
            "fairness_mitigation_error_weight": float(fairness_mitigation_error_weight),
            "fairness_mitigation_dpd_weight": float(fairness_mitigation_dpd_weight),
            "fairness_mitigation_eod_weight": float(fairness_mitigation_eod_weight),
            "pretrain_epochs": int(pretrain_epochs),
            "pretrain_lr": (None if pretrain_lr is None else float(pretrain_lr)),
            "pretrain_weight_decay": (None if pretrain_weight_decay is None else float(pretrain_weight_decay)),
            "pretrain_mode": pretrain_mode,
            "pretrain_probe_epochs": int(pretrain_probe_epochs),
            "pretrain_probe_lr": (None if pretrain_probe_lr is None else float(pretrain_probe_lr)),
            "finetune_train_max_n": (None if finetune_train_max_n is None else int(finetune_train_max_n)),
            "causal_dr": bool(causal_dr),
            "causal_delta": float(causal_delta),
            "causal_ratio_clip": float(causal_ratio_clip),
        },
        "metrics": {
            "deepmix": deepmix_metric_obj,
            "ols": ols_metric_obj,
            "qgcomp": qg_metric_obj,
            "wqs": wqs_metric_obj,
            **({"bkmr": bkmr_metric_obj} if bkmr_metric_obj is not None else {}),
            **({"bqmr_proxy": bqmr_metric_obj} if bqmr_metric_obj is not None else {}),
            **({"bqmr_bayes": bqmr_bayes_metric_obj} if bqmr_bayes_metric_obj is not None else {}),
            **({"random_forest": rf_metric_obj} if rf_metric_obj is not None else {}),
            **({"hist_gbm": hgb_metric_obj} if hgb_metric_obj is not None else {}),
        },
        "mixture": {
            "ols_psi": float(beta_ols.sum()),
            "qgcomp_psi": float(qg.psi),
            "wqs_psi": float(wqs.psi),
            "deepmix_psi_grad_sum": float(mean_grads.sum()),
            "deepmix_psi_delta1": (
                float(
                    np.mean(
                        (
                            (ols.predict(np.concatenate([Xte + 1.0, Cte], axis=1) if Cte is not None else Xte + 1.0) - yhat_ols)
                            + (
                                model.predict(Xte_dm_shift1, Cte, device=explain_device)
                                - model.predict(Xte_dm, Cte, device=explain_device)
                            )
                        )
                    )
                )
                if deepmix_linear_head
                else float(
                    np.mean(
                        model.predict(Xte_dm_shift1, Cte, device=explain_device)
                        - model.predict(Xte_dm, Cte, device=explain_device)
                    )
                )
            ),
        },
        "weights": {
            "rows": [
                {
                    "exposure": exposures[i],
                    "deepmix_grad_mean": float(mean_grads[i]),
                    "deepmix_absnorm": float(w_dm_abs[i]),
                    "deepmix_posnorm": float(w_dm_pos[i]),
                    "deepmix_negnorm": float(w_dm_neg[i]),
                    **(
                        {"deepmix_shap_absnorm": float(deepmix_shap_absnorm.get(exposures[i], 0.0))}
                        if bool(deepmix_shap_report.get("enabled"))
                        else {}
                    ),
                    "ols_beta": float(beta_ols[i]),
                    "ols_absnorm": float(w_ols_abs[i]),
                    "ols_posnorm": float(w_ols_pos[i]),
                    "ols_negnorm": float(w_ols_neg[i]),
                    "qgcomp_beta": float(beta_qg[i]),
                    "qgcomp_absnorm": float(w_qg_abs[i]),
                    "qgcomp_posnorm": float(w_qg_pos[i]),
                    "qgcomp_negnorm": float(w_qg_neg[i]),
                    "wqs_weight": float(wqs.weights[i]),
                    "wqs_beta": float(wqs.beta_exposures[i]),
                    **(
                        {"emt_token_effect_mean": float(token_eff_mean[i])}
                        if token_eff_mean is not None
                        else {}
                    ),
                    **(
                        {
                            "deepmix_perm_delta_mse": float(
                                perm_row_by_exposure.get(exposures[i], {}).get("delta_mse_mean", 0.0)
                            ),
                            "deepmix_perm_pvalue": float(
                                perm_row_by_exposure.get(exposures[i], {}).get("pvalue_one_sided", 1.0)
                            ),
                            "deepmix_selected_perm_bonf": bool(
                                perm_row_by_exposure.get(exposures[i], {}).get("selected_bonferroni", False)
                            ),
                            "deepmix_selected_perm_bh": bool(
                                perm_row_by_exposure.get(exposures[i], {}).get("selected_bh_fdr", False)
                            ),
                        }
                        if bool(importance_perm_report.get("enabled"))
                        else {}
                    ),
                }
                for i in range(len(exposures))
            ]
        },
        "interactions": {
            "source": interaction_source,
            "top_attention_pairs": top_pairs,
            "surfaces": interaction_surfaces,
        },
        "dose_response": {
            "enabled": bool(dose_response),
            "grid_size": int(dose_response_grid),
            "curves": dose_response_curves,
        },
        "explainability": {
            "deepmix_shap": deepmix_shap_report,
            "deepmix_permutation_importance": importance_perm_report,
        },
        "deepmix_train": {
            "history_tail": train_info["history"][-5:],
            "best_epoch": int(train_info["best_epoch"]),
            "best_metric": float(train_info["best_metric"]),
            "stopped_epoch": int(train_info["stopped_epoch"]),
            "pretraining": pretrain_info,
            "probe_first": probe_info,
            "selected_hyperparams": {
                "model_arch": model_arch,
                "hidden_dim": int(best_params["hidden_dim"]),
                "lr": float(best_params["lr"]),
                "batch_size": int(best_params["batch_size"]),
                "weight_decay": float(best_params["weight_decay"]),
                "tf_n_heads": int(tf_n_heads),
                "tf_n_layers": int(tf_n_layers),
                "tf_ff_mult": float(tf_ff_mult),
                "tf_dropout": float(tf_dropout),
                "emt_quantile_bins": int(emt_quantile_bins),
                "emt_use_vsn": bool(emt_use_vsn),
                "emt_vsn_hidden": int(emt_vsn_hidden),
                "emt_attention_l1": float(emt_attention_l1),
                "emt_gate_l1": float(emt_gate_l1),
                "emt_monotonicity": float(emt_monotonicity),
                "emt_monotonicity_delta": float(emt_monotonicity_delta),
                "emt_use_cnn_stem": bool(emt_use_cnn_stem),
                "emt_cnn_kernel_size": int(emt_cnn_kernel_size),
                "emt_use_cross_attention": bool(emt_use_cross_attention),
                "emt_pairwise_l1": float(emt_pairwise_l1),
                "emt_pairwise_topk": int(emt_pairwise_topk),
                "emt_pairwise_symmetric_forward": bool(emt_pairwise_symmetric_forward),
                "emt_pairwise_symmetry": float(emt_pairwise_symmetry),
                "emt_token_dropout": float(emt_token_dropout),
                "emt_gate_entropy": float(emt_gate_entropy),
                "emt_component_balance": float(emt_component_balance),
                "emt_component_balance_target": float(emt_component_balance_target),
            },
        },
        "uncertainty": uncertainty,
        "tuning": (optuna_info if optuna_info is not None else {"enabled": False}),
        "ml_baselines": ml_baselines,
        "additional_baselines": {
            "bkmr": bkmr_info,
            "bqmr_proxy": bqmr_info,
            "bqmr_bayes": bqmr_bayes_info,
        },
        "fairness": fairness_report,
        "robustness_missing": robustness_missing,
        "robustness_noise": robustness_noise,
        "runtime": {"device_train": dev, "device_explain": explain_device},
    }

    if causal_dr:
        if deepmix_linear_head:
            feats_obs = np.concatenate([Xte, Cte], axis=1) if Cte is not None else Xte
            feats_shift = np.concatenate([Xte + float(causal_delta), Cte], axis=1) if Cte is not None else (Xte + float(causal_delta))
            q_obs = ols.predict(feats_obs) + model.predict(Xte_dm, Cte, device=explain_device)
            q_shift = ols.predict(feats_shift) + model.predict(Xte_dm_shift_causal, Cte, device=explain_device)
        else:
            q_obs = model.predict(Xte_dm, Cte, device=explain_device)
            q_shift = model.predict(Xte_dm_shift_causal, Cte, device=explain_device)
        report["causal_shift"] = {
            "type": "one_step_dr_shift",
            "delta": float(causal_delta),
            "delta_scale": "standardized" if standardize else "raw",
            **estimate_shift_dr(
                y=yte,
                X=Xte,
                C=Cte,
                q_obs=q_obs,
                q_shift=q_shift,
                delta=float(causal_delta),
                ratio_clip=float(causal_ratio_clip),
            ),
        }
    else:
        report["causal_shift"] = {"enabled": False}

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    return report
