from __future__ import annotations

from typing import Any

import numpy as np

try:
    import pandas as pd
except ModuleNotFoundError as e:  # pragma: no cover
    raise ModuleNotFoundError(
        "deepmix.fit requires pandas. Install with `pip install -e '.[data]'`."
    ) from e


def _evaluate_fairness_binary(
    *,
    y_true: np.ndarray,
    pred_by_model: dict[str, np.ndarray],
    sensitive_df: "pd.DataFrame",
    label_quantile: float,
    positive_above: bool,
    min_group_n: int,
    y_true_train: np.ndarray | None = None,
    pred_by_model_train: dict[str, np.ndarray] | None = None,
    sensitive_df_train: "pd.DataFrame | None" = None,
    mitigation: str = "none",
    mitigation_models: list[str] | None = None,
    mitigation_grid_size: int = 31,
    mitigation_max_iters: int = 4,
    mitigation_error_weight: float = 0.25,
    mitigation_dpd_weight: float = 1.0,
    mitigation_eod_weight: float = 1.0,
) -> dict[str, Any]:
    """
    Group fairness summary (DPD/EOD) on a binarized outcome derived from y_true.
    """
    if sensitive_df is None or sensitive_df.shape[1] == 0:
        return {"enabled": False, "note": "No sensitive columns provided"}
    if not (0.0 < float(label_quantile) < 1.0):
        raise ValueError("fairness_label_quantile must be in (0,1)")
    if int(min_group_n) <= 0:
        raise ValueError("fairness_min_group_n must be > 0")
    mitigation = str(mitigation).strip().lower()
    if mitigation not in ("none", "group_threshold"):
        raise ValueError("fairness_mitigation must be one of: none, group_threshold")
    if int(mitigation_grid_size) < 5:
        raise ValueError("fairness_mitigation_grid_size must be >= 5")
    if int(mitigation_max_iters) <= 0:
        raise ValueError("fairness_mitigation_max_iters must be > 0")
    if float(mitigation_error_weight) < 0.0:
        raise ValueError("fairness_mitigation_error_weight must be >= 0")
    if float(mitigation_dpd_weight) < 0.0:
        raise ValueError("fairness_mitigation_dpd_weight must be >= 0")
    if float(mitigation_eod_weight) < 0.0:
        raise ValueError("fairness_mitigation_eod_weight must be >= 0")

    y = np.asarray(y_true, dtype=float).reshape(-1)
    if y_true_train is not None and np.asarray(y_true_train).size > 0:
        y_ref = np.asarray(y_true_train, dtype=float).reshape(-1)
        threshold_source = "train"
    else:
        y_ref = y
        threshold_source = "test"
    thr = float(np.quantile(y_ref, float(label_quantile)))
    y_bin = (y >= thr) if bool(positive_above) else (y <= thr)
    y_bin_train: np.ndarray | None = None
    if y_true_train is not None and np.asarray(y_true_train).size > 0:
        ytr = np.asarray(y_true_train, dtype=float).reshape(-1)
        y_bin_train = (ytr >= thr) if bool(positive_above) else (ytr <= thr)
        y_bin_train = y_bin_train.astype(int)

    def _group_labels(v: np.ndarray, meta: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        arr = np.asarray(v)
        if meta is not None and str(meta.get("encoding")) == "median_split":
            med = float(meta.get("median", 0.0))
            arrf = pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype=float)
            finite = np.isfinite(arrf)
            lab = np.where(
                finite,
                np.where(arrf <= med, f"<=median({med:.4g})", f">median({med:.4g})"),
                "__nan__",
            )
            return lab.astype(object), {"encoding": "median_split", "median": med}
        if np.issubdtype(arr.dtype, np.number):
            finite = np.isfinite(arr)
            vals = arr[finite]
            uniq = np.unique(vals)
            if uniq.size <= 10:
                lab = np.full(arr.shape[0], "__nan__", dtype=object)
                for u in uniq:
                    lab[arr == u] = str(u)
                return lab, {"encoding": "categorical_numeric", "n_unique": int(uniq.size), "values": [str(u) for u in uniq]}
            med = float(np.median(vals)) if vals.size else 0.0
            lab = np.where(
                finite,
                np.where(arr <= med, f"<=median({med:.4g})", f">median({med:.4g})"),
                "__nan__",
            )
            return lab.astype(object), {"encoding": "median_split", "median": med}
        s = pd.Series(arr).astype("string").fillna("__nan__")
        uniq = sorted(set([str(x) for x in s.to_numpy(dtype=object)]))
        return s.to_numpy(dtype=object), {"encoding": "categorical_string", "values": uniq}

    def _metric_for_groups(yb: np.ndarray, pb: np.ndarray, g: np.ndarray) -> dict[str, Any]:
        rows = []
        sel_vals: list[float] = []
        tpr_vals: list[float] = []
        fpr_vals: list[float] = []
        for gg in np.unique(g):
            idx = g == gg
            n = int(np.sum(idx))
            if n < int(min_group_n):
                continue
            y_g = yb[idx]
            p_g = pb[idx]
            sel = float(np.mean(p_g))
            pos = y_g == 1
            neg = y_g == 0
            tpr = float(np.mean(p_g[pos])) if np.any(pos) else float("nan")
            fpr = float(np.mean(p_g[neg])) if np.any(neg) else float("nan")
            rows.append(
                {
                    "group": str(gg),
                    "n": n,
                    "selection_rate": sel,
                    "tpr": tpr,
                    "fpr": fpr,
                }
            )
            sel_vals.append(sel)
            if np.isfinite(tpr):
                tpr_vals.append(tpr)
            if np.isfinite(fpr):
                fpr_vals.append(fpr)

        dpd = float(max(sel_vals) - min(sel_vals)) if len(sel_vals) >= 2 else float("nan")
        tpr_gap = float(max(tpr_vals) - min(tpr_vals)) if len(tpr_vals) >= 2 else float("nan")
        fpr_gap = float(max(fpr_vals) - min(fpr_vals)) if len(fpr_vals) >= 2 else float("nan")
        eod = float(max(tpr_gap, fpr_gap)) if (np.isfinite(tpr_gap) and np.isfinite(fpr_gap)) else float("nan")
        if np.isnan(eod) and np.isfinite(tpr_gap):
            eod = float(tpr_gap)
        if np.isnan(eod) and np.isfinite(fpr_gap):
            eod = float(fpr_gap)
        return {
            "rows": rows,
            "dpd": dpd,
            "equalized_odds_diff": eod,
            "tpr_gap": tpr_gap,
            "fpr_gap": fpr_gap,
        }

    def _predict_binary_with_group_thresholds(
        yhat: np.ndarray,
        groups: np.ndarray,
        thresholds: dict[str, float],
    ) -> np.ndarray:
        yy = np.asarray(yhat, dtype=float).reshape(-1)
        pb = np.zeros(yy.shape[0], dtype=bool)
        for gg in np.unique(groups):
            idx = groups == gg
            thr_g = float(thresholds.get(str(gg), thr))
            if bool(positive_above):
                pb[idx] = yy[idx] >= thr_g
            else:
                pb[idx] = yy[idx] <= thr_g
        return pb.astype(int)

    mitigation_models_set = set()
    if mitigation == "group_threshold":
        mitigation_models_set = set(["deepmix"] if mitigation_models is None else [str(m) for m in mitigation_models])

    def _optimize_group_thresholds(
        *,
        yb_train: np.ndarray,
        yhat_train: np.ndarray,
        g_train: np.ndarray,
    ) -> dict[str, Any] | None:
        groups = []
        for gg in np.unique(g_train):
            if int(np.sum(g_train == gg)) >= int(min_group_n):
                groups.append(str(gg))
        if len(groups) < 2:
            return None

        qs = np.linspace(0.02, 0.98, int(mitigation_grid_size))
        cand = np.quantile(np.asarray(yhat_train, dtype=float).reshape(-1), qs)
        cand = np.unique(np.asarray(cand, dtype=float))
        if cand.size == 0:
            cand = np.array([float(thr)], dtype=float)
        if not np.any(np.isclose(cand, float(thr))):
            cand = np.unique(np.concatenate([cand, np.array([float(thr)], dtype=float)]))

        def _objective(th_map: dict[str, float]) -> tuple[float, dict[str, Any], float]:
            pb = _predict_binary_with_group_thresholds(yhat_train, g_train, th_map)
            met = _metric_for_groups(yb_train, pb, g_train)
            dpd = float(met["dpd"]) if np.isfinite(met["dpd"]) else 1.0
            eod = float(met["equalized_odds_diff"]) if np.isfinite(met["equalized_odds_diff"]) else 1.0
            err = float(np.mean(pb != yb_train))
            obj = (
                float(mitigation_dpd_weight) * dpd
                + float(mitigation_eod_weight) * eod
                + float(mitigation_error_weight) * err
            )
            return obj, met, err

        best_map = {gk: float(thr) for gk in groups}
        best_obj, best_train_metrics, best_train_err = _objective(best_map)
        for _ in range(int(mitigation_max_iters)):
            improved = False
            for gk in groups:
                local_best_thr = best_map[gk]
                local_best_obj = best_obj
                local_best_met = best_train_metrics
                local_best_err = best_train_err
                for t in cand:
                    th_try = dict(best_map)
                    th_try[gk] = float(t)
                    obj_try, met_try, err_try = _objective(th_try)
                    if obj_try + 1e-12 < local_best_obj:
                        local_best_obj = obj_try
                        local_best_thr = float(t)
                        local_best_met = met_try
                        local_best_err = err_try
                if local_best_obj + 1e-12 < best_obj:
                    best_map[gk] = local_best_thr
                    best_obj = local_best_obj
                    best_train_metrics = local_best_met
                    best_train_err = local_best_err
                    improved = True
            if not improved:
                break

        return {
            "group_thresholds": {k: float(v) for k, v in best_map.items()},
            "train_metrics": best_train_metrics,
            "train_error_rate": float(best_train_err),
            "train_objective": float(best_obj),
            "objective_weights": {
                "dpd": float(mitigation_dpd_weight),
                "equalized_odds_diff": float(mitigation_eod_weight),
                "classification_error": float(mitigation_error_weight),
            },
        }

    attributes = {}
    for col in sensitive_df.columns:
        g, meta = _group_labels(sensitive_df[col].to_numpy())
        g_train = None
        if (
            sensitive_df_train is not None
            and col in sensitive_df_train.columns
            and y_bin_train is not None
        ):
            g_train, _ = _group_labels(sensitive_df_train[col].to_numpy(), meta=meta)
        model_scores: dict[str, Any] = {}
        for mname, yhat in pred_by_model.items():
            pb = (np.asarray(yhat, dtype=float).reshape(-1) >= thr) if bool(positive_above) else (
                np.asarray(yhat, dtype=float).reshape(-1) <= thr
            )
            base_metrics = _metric_for_groups(y_bin.astype(int), pb.astype(int), g)
            entry: dict[str, Any] = dict(base_metrics)

            if (
                mitigation == "group_threshold"
                and mname in mitigation_models_set
                and pred_by_model_train is not None
                and y_bin_train is not None
                and g_train is not None
                and mname in pred_by_model_train
            ):
                fit_mit = _optimize_group_thresholds(
                    yb_train=y_bin_train.astype(int),
                    yhat_train=np.asarray(pred_by_model_train[mname], dtype=float).reshape(-1),
                    g_train=g_train,
                )
                if fit_mit is not None:
                    pb_mit_te = _predict_binary_with_group_thresholds(
                        np.asarray(yhat, dtype=float).reshape(-1),
                        g,
                        fit_mit["group_thresholds"],
                    )
                    entry["mitigated"] = _metric_for_groups(y_bin.astype(int), pb_mit_te.astype(int), g)
                    entry["mitigation"] = {
                        "method": "group_threshold",
                        "optimized_on": "train",
                        **fit_mit,
                    }
            model_scores[mname] = entry
        attributes[str(col)] = {
            "group_encoding": meta,
            "models": model_scores,
        }

    return {
        "enabled": True,
        "label_quantile": float(label_quantile),
        "label_threshold": float(thr),
        "label_threshold_source": threshold_source,
        "positive_label_rule": (">= threshold" if positive_above else "<= threshold"),
        "min_group_n": int(min_group_n),
        "mitigation": {
            "enabled": mitigation == "group_threshold",
            "method": mitigation,
            "models": sorted(list(mitigation_models_set)),
            "grid_size": int(mitigation_grid_size),
            "max_iters": int(mitigation_max_iters),
            "objective_weights": {
                "dpd": float(mitigation_dpd_weight),
                "equalized_odds_diff": float(mitigation_eod_weight),
                "classification_error": float(mitigation_error_weight),
            },
        },
        "attributes": attributes,
    }


def _set_requires_grad(module: Any, flag: bool) -> None:
    if module is None:
        return
    for p in module.parameters():
        p.requires_grad = bool(flag)


def _set_emt_probe_trainable(model: Any) -> bool:
    """
    Freeze EMT encoder and keep probe/head trainable.
    Returns True when model looked like EMT and was updated.
    """
    if not hasattr(model, "blocks") or not hasattr(model, "token_probe"):
        return False
    _set_requires_grad(model, False)
    _set_requires_grad(getattr(model, "token_probe", None), True)
    _set_requires_grad(getattr(model, "confounder_linear", None), True)
    if hasattr(model, "bias") and getattr(model, "bias") is not None:
        model.bias.requires_grad = True
    return True


def _set_all_trainable(model: Any) -> None:
    _set_requires_grad(model, True)
