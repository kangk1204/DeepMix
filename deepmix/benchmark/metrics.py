"""Benchmark metrics: regression, classification, selection quality, calibration."""

from __future__ import annotations

from typing import Iterable

import numpy as np


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MSE, RMSE, MAE, R2, Pearson for continuous outcomes."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    err = y_pred - y_true
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1.0 - np.sum(err**2) / max(ss_tot, 1e-12))
    if y_true.std() > 0 and y_pred.std() > 0:
        pearson = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        pearson = 0.0
    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2, "pearson": pearson}


def classification_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """AUC, accuracy, Brier, F1 for binary outcomes."""
    from sklearn.metrics import roc_auc_score, brier_score_loss, f1_score, accuracy_score

    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=float).reshape(-1)
    y_prob = np.clip(y_prob, 1e-7, 1 - 1e-7)

    if len(np.unique(y_true)) < 2:
        return {"auc": float("nan"), "accuracy": float("nan"), "brier": float("nan"), "f1": float("nan")}

    y_pred = (y_prob >= threshold).astype(int)
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def selection_metrics(
    true_active: Iterable[int],
    pred_selected: np.ndarray | list[int] | None = None,
    importance: np.ndarray | None = None,
    p: int | None = None,
    threshold: float = 0.5,
) -> dict[str, float]:
    """
    Feature-selection metrics.

    Selection rule precedence:
      1. If ``pred_selected`` is given, it defines the selection set
         (binary mask, bool array, or list of indices). ``importance`` is
         then used only to compute AUROC of the ranking.
      2. If only ``importance`` is given, the selection set is derived by
         normalizing |importance| / max(|importance|) and thresholding at
         ``threshold`` (default 0.5).

    Returns: precision, recall (=sensitivity), specificity, F1, FDR, AUROC (if importance given).
    """
    true_active = set(int(i) for i in true_active)

    if pred_selected is None and importance is None:
        raise ValueError("Provide either pred_selected or importance")

    if pred_selected is not None:
        ps = np.asarray(pred_selected)
        if ps.ndim == 1 and (ps.dtype == bool or set(np.unique(ps)).issubset({0, 1})):
            if p is None:
                p = len(ps)
            pred = set(int(i) for i in np.where(ps.astype(bool))[0])
        else:
            pred = set(int(i) for i in np.asarray(pred_selected).reshape(-1))
            if p is None:
                fallback_max = max(true_active) if true_active else 0
                pred_max = max(pred) if pred else 0
                p = max(pred_max, fallback_max) + 1
        if p is None and importance is not None:
            p = len(np.asarray(importance).reshape(-1))
    else:
        imp = np.asarray(importance, dtype=float).reshape(-1)
        if p is None:
            p = len(imp)
        # Normalize to [0,1] for thresholding
        max_imp = float(np.max(np.abs(imp))) if imp.size else 1.0
        norm = np.abs(imp) / max(max_imp, 1e-12)
        pred = set(int(i) for i in np.where(norm >= threshold)[0])

    inactive = set(range(p)) - true_active
    tp = len(pred & true_active)
    fp = len(pred & inactive)
    fn = len(true_active - pred)
    tn = len(inactive - pred)

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    fdr = fp / max(tp + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    out = {
        "precision": float(precision),
        "recall": float(recall),
        "sensitivity": float(recall),
        "specificity": float(specificity),
        "fdr": float(fdr),
        "f1": float(f1),
        "n_selected": float(len(pred)),
    }

    # AUROC of ranking if importance is given
    if importance is not None and len(true_active) > 0 and len(inactive) > 0:
        from sklearn.metrics import roc_auc_score

        y_mask = np.zeros(p, dtype=int)
        for i in true_active:
            y_mask[i] = 1
        out["auroc_selection"] = float(roc_auc_score(y_mask, np.abs(importance)))
    else:
        out["auroc_selection"] = float("nan")

    return out


def calibration_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10
) -> dict[str, float]:
    """
    Calibration diagnostics for regression (predictive interval coverage)
    or classification (ECE, reliability).

    For regression: returns nothing informative without intervals.
    For classification: Expected Calibration Error.
    """
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)

    # Classification-like if predictions are in [0,1]
    is_proba = bool(np.all((y_pred >= 0) & (y_pred <= 1)) and set(np.unique(y_true)).issubset({0, 1}))

    if not is_proba:
        return {}

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_pred >= bins[i]) & (y_pred < bins[i + 1] if i < n_bins - 1 else y_pred <= bins[i + 1])
        if mask.sum() == 0:
            continue
        acc_bin = float(y_true[mask].mean())
        conf_bin = float(y_pred[mask].mean())
        ece += (mask.sum() / len(y_true)) * abs(acc_bin - conf_bin)

    return {"ece": float(ece)}


def coverage_width(
    y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> dict[str, float]:
    """Coverage probability and mean interval width for predictive intervals."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    lo = np.asarray(lo, dtype=float).reshape(-1)
    hi = np.asarray(hi, dtype=float).reshape(-1)
    cov = float(np.mean((y_true >= lo) & (y_true <= hi)))
    width = float(np.mean(hi - lo))
    return {"coverage": cov, "mean_width": width}
