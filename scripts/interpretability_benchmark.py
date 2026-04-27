"""Interpretability benchmark utilities for DeepMix-ICL.

This script complements the predictive full benchmark. It quantifies whether
an explanation layer recovers the ground-truth mixture structure in synthetic
or semi-synthetic settings:

- active-feature recovery
- importance/rank fidelity
- direction fidelity
- interaction recovery
- dose-response fidelity
- uncertainty and FDR calibration

The CLI can summarize existing project artifacts and can also run a
deterministic synthetic smoke benchmark that exercises every metric without
fitting TabPFN or DeepMix.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from deepmix.benchmark.metrics import coverage_width, selection_metrics
from deepmix.benchmark.nhanes_like import NhanesLikeConfig, simulate_nhanes_like


MetricRow = dict[str, Any]


def _to_1d(values: Any, dtype: type = float) -> np.ndarray:
    return np.asarray(values, dtype=dtype).reshape(-1)


def _finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _safe_corr(x: np.ndarray, y: np.ndarray, kind: str) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 2:
        return float("nan")
    xx = x[mask]
    yy = y[mask]
    if float(np.std(xx)) <= 1e-12 or float(np.std(yy)) <= 1e-12:
        return float("nan")
    if kind == "pearson":
        return float(np.corrcoef(xx, yy)[0, 1])
    if kind == "spearman":
        from scipy import stats

        return float(stats.spearmanr(xx, yy).correlation)
    if kind == "kendall":
        from scipy import stats

        return float(stats.kendalltau(xx, yy).correlation)
    raise ValueError(f"unknown correlation kind: {kind}")


def _top_k_indices(scores: np.ndarray, k: int) -> set[int]:
    if k <= 0 or scores.size == 0:
        return set()
    k = min(int(k), scores.size)
    order = np.argsort(-np.nan_to_num(np.abs(scores), nan=-np.inf))
    return set(int(i) for i in order[:k])


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    if labels.sum() <= 0:
        return float("nan")
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(labels.astype(int), np.nan_to_num(scores, nan=0.0)))


def _roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    if labels.sum() <= 0 or labels.sum() >= len(labels):
        return float("nan")
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels.astype(int), np.nan_to_num(scores, nan=0.0)))


def truth_vectors_from_simulator_truth(truth: dict[str, Any], p: int | None = None) -> dict[str, np.ndarray]:
    """Build feature-level ground-truth vectors from ``simulate_nhanes_like`` truth.

    ``true_importance`` accumulates absolute linear, quadratic, and pairwise
    interaction signal per feature. ``true_signed`` is intentionally narrower:
    it uses the linear coefficient sign because quadratic and pairwise terms do
    not define a single univariate direction.
    """
    beta_linear = _to_1d(truth.get("beta_linear", []), float)
    beta_quadratic = _to_1d(truth.get("beta_quadratic", []), float)
    if p is None:
        p = int(max(beta_linear.size, beta_quadratic.size))
    if beta_linear.size < p:
        beta_linear = np.pad(beta_linear, (0, p - beta_linear.size))
    if beta_quadratic.size < p:
        beta_quadratic = np.pad(beta_quadratic, (0, p - beta_quadratic.size))

    importance = np.abs(beta_linear[:p]) + np.abs(beta_quadratic[:p])
    interaction_share = np.zeros(p, dtype=float)
    for pair, theta in zip(truth.get("interaction_pairs", []), truth.get("interaction_thetas", [])):
        if len(pair) != 2:
            continue
        i, j = int(pair[0]), int(pair[1])
        if 0 <= i < p and 0 <= j < p:
            val = abs(float(theta)) / 2.0
            interaction_share[i] += val
            interaction_share[j] += val
    importance = importance + interaction_share

    active_idx = truth.get("active_idx")
    if active_idx is None:
        active = np.flatnonzero(importance > 1e-12)
    else:
        active = np.asarray([int(i) for i in active_idx], dtype=int)

    return {
        "true_importance": importance,
        "true_signed": beta_linear[:p].astype(float),
        "active_idx": active,
    }


def active_recovery_metrics(
    true_active: Iterable[int],
    importance: Iterable[float] | None = None,
    selected: Iterable[int] | Iterable[bool] | None = None,
    p: int | None = None,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Feature-selection recovery metrics, including AUPRC and top-k F1."""
    selected_for_metrics = selected
    if importance is not None:
        imp = _to_1d(importance, float)
        if p is None:
            p = int(imp.size)
    elif selected is not None:
        sel_arr = np.asarray(selected)
        if p is None and sel_arr.ndim == 1 and sel_arr.dtype == bool:
            p = int(sel_arr.size)
        imp = None
    else:
        raise ValueError("Provide importance, selected, or both")

    if p is None:
        raise ValueError("p could not be inferred")
    if selected is not None:
        sel_arr = np.asarray(selected)
        looks_like_mask = (
            sel_arr.ndim == 1
            and sel_arr.size == int(p)
            and (sel_arr.dtype == bool or set(np.unique(sel_arr)).issubset({0, 1}))
        )
        if not looks_like_mask:
            mask = np.zeros(int(p), dtype=bool)
            for idx in np.asarray(list(selected), dtype=int).reshape(-1):
                if 0 <= int(idx) < int(p):
                    mask[int(idx)] = True
            selected_for_metrics = mask

    base = selection_metrics(true_active, pred_selected=selected_for_metrics, importance=imp, p=p, threshold=threshold)

    labels = np.zeros(int(p), dtype=int)
    active = [int(i) for i in true_active if 0 <= int(i) < int(p)]
    labels[active] = 1
    n_true = int(labels.sum())

    if imp is not None:
        scores = np.nan_to_num(np.abs(imp), nan=0.0)
        base["auprc_selection"] = _average_precision(labels, scores)
        top = _top_k_indices(scores, n_true)
        pred_top = np.zeros(int(p), dtype=int)
        for i in top:
            pred_top[i] = 1
        tp = int(((pred_top == 1) & (labels == 1)).sum())
        fp = int(((pred_top == 1) & (labels == 0)).sum())
        fn = int(((pred_top == 0) & (labels == 1)).sum())
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        base["top_k_precision"] = float(precision)
        base["top_k_recall"] = float(recall)
        base["top_k_f1"] = float(2 * precision * recall / max(1e-12, precision + recall))
    else:
        base["auprc_selection"] = float("nan")
        base["top_k_precision"] = float("nan")
        base["top_k_recall"] = float("nan")
        base["top_k_f1"] = float("nan")

    base["n_true_active"] = float(n_true)
    return base


def importance_fidelity_metrics(
    true_importance: Iterable[float],
    estimated_importance: Iterable[float],
    k: int | None = None,
) -> dict[str, float]:
    """Rank and magnitude agreement between true and estimated importance."""
    truth = _to_1d(true_importance, float)
    estimate = _to_1d(estimated_importance, float)
    if truth.size != estimate.size:
        raise ValueError("true_importance and estimated_importance must have the same length")

    active = np.flatnonzero(np.abs(truth) > 1e-12)
    if k is None:
        k = max(1, int(active.size))
    true_top = _top_k_indices(truth, k)
    est_top = _top_k_indices(estimate, k)
    overlap = len(true_top & est_top) / max(1, len(true_top))

    return {
        "spearman": _safe_corr(np.abs(truth), np.abs(estimate), "spearman"),
        "kendall": _safe_corr(np.abs(truth), np.abs(estimate), "kendall"),
        "pearson_abs": _safe_corr(np.abs(truth), np.abs(estimate), "pearson"),
        "top_k_overlap": float(overlap),
        "k": float(k),
    }


def direction_fidelity_metrics(
    true_signed: Iterable[float],
    estimated_signed: Iterable[float],
    active_idx: Iterable[int] | None = None,
) -> dict[str, float]:
    """Feature-effect sign agreement on active directional features."""
    truth = _to_1d(true_signed, float)
    estimate = _to_1d(estimated_signed, float)
    if truth.size != estimate.size:
        raise ValueError("true_signed and estimated_signed must have the same length")
    if active_idx is None:
        idx = np.flatnonzero(np.abs(truth) > 1e-12)
    else:
        idx = np.asarray([int(i) for i in active_idx if 0 <= int(i) < truth.size], dtype=int)
        idx = idx[np.abs(truth[idx]) > 1e-12]
    if idx.size == 0:
        return {"sign_accuracy": float("nan"), "n_directional": 0.0}
    truth_sign = np.sign(truth[idx])
    estimate_sign = np.sign(estimate[idx])
    return {
        "sign_accuracy": float(np.mean(truth_sign == estimate_sign)),
        "n_directional": float(idx.size),
    }


def _normalize_pair(pair: Iterable[int]) -> tuple[int, int]:
    a, b = [int(x) for x in pair]
    return (a, b) if a < b else (b, a)


def interaction_recovery_metrics(
    true_pairs: Iterable[Iterable[int]],
    pair_scores: dict[tuple[int, int], float] | dict[str, float],
    true_signs: dict[tuple[int, int], float] | dict[str, float] | None = None,
    estimated_signs: dict[tuple[int, int], float] | dict[str, float] | None = None,
) -> dict[str, float]:
    """Recover true interacting exposure pairs from scored pair candidates."""
    scores: dict[tuple[int, int], float] = {}
    for key, value in pair_scores.items():
        if isinstance(key, str):
            parts = key.replace(",", "_").split("_")
            if len(parts) != 2:
                continue
            pair = _normalize_pair((int(parts[0]), int(parts[1])))
        else:
            pair = _normalize_pair(key)
        scores[pair] = float(value)

    all_pairs = sorted(scores)
    if not all_pairs:
        return {
            "auroc": float("nan"),
            "auprc": float("nan"),
            "top_k_precision": float("nan"),
            "top_k_recall": float("nan"),
            "f1": float("nan"),
            "n_true": 0.0,
            "n_pairs": 0.0,
        }

    true_set = {_normalize_pair(p) for p in true_pairs}
    labels = np.array([1 if pair in true_set else 0 for pair in all_pairs], dtype=int)
    values = np.array([scores[pair] for pair in all_pairs], dtype=float)
    n_true = int(labels.sum())
    top = _top_k_indices(values, n_true)
    pred = np.zeros_like(labels)
    for i in top:
        pred[i] = 1
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)

    out = {
        "auroc": _roc_auc(labels, values),
        "auprc": _average_precision(labels, values),
        "top_k_precision": float(precision),
        "top_k_recall": float(recall),
        "f1": float(f1),
        "n_true": float(n_true),
        "n_pairs": float(len(all_pairs)),
    }

    if true_signs is not None and estimated_signs is not None and true_set:
        ts = {_normalize_pair(k.split("_") if isinstance(k, str) else k): float(v) for k, v in true_signs.items()}
        es = {_normalize_pair(k.split("_") if isinstance(k, str) else k): float(v) for k, v in estimated_signs.items()}
        comparable = [pair for pair in true_set if pair in ts and pair in es and ts[pair] != 0 and es[pair] != 0]
        if comparable:
            out["interaction_sign_accuracy"] = float(
                np.mean([np.sign(ts[pair]) == np.sign(es[pair]) for pair in comparable])
            )
            out["n_signed_interactions"] = float(len(comparable))
    return out


def dose_response_fidelity_metrics(
    true_grid: Iterable[float],
    true_response: Iterable[float],
    estimated_grid: Iterable[float],
    estimated_response: Iterable[float],
    expected_monotonic: str | None = None,
) -> dict[str, float]:
    """Compare an estimated marginal dose-response curve to known truth."""
    x_true = _to_1d(true_grid, float)
    y_true = _to_1d(true_response, float)
    x_est = _to_1d(estimated_grid, float)
    y_est = _to_1d(estimated_response, float)
    if x_true.size != y_true.size or x_est.size != y_est.size:
        raise ValueError("grid and response lengths must match")
    if x_true.size < 2 or x_est.size < 2:
        raise ValueError("at least two grid points are required")

    order = np.argsort(x_est)
    y_est_interp = np.interp(x_true, x_est[order], y_est[order])
    diff = y_est_interp - y_true

    if expected_monotonic is None:
        trend = float(y_true[-1] - y_true[0])
        expected_monotonic = "increasing" if trend >= 0 else "decreasing"
    dy = np.diff(y_est_interp)
    if expected_monotonic == "increasing":
        violations = int(np.sum(dy < -1e-9))
    elif expected_monotonic == "decreasing":
        violations = int(np.sum(dy > 1e-9))
    else:
        raise ValueError("expected_monotonic must be increasing, decreasing, or None")

    return {
        "curve_rmse": float(np.sqrt(np.mean(diff**2))),
        "curve_mae": float(np.mean(np.abs(diff))),
        "curve_pearson": _safe_corr(y_true, y_est_interp, "pearson"),
        "curve_spearman": _safe_corr(y_true, y_est_interp, "spearman"),
        "monotonicity_violations": float(violations),
        "monotonicity_violation_rate": float(violations / max(1, y_est_interp.size - 1)),
    }


def uncertainty_calibration_metrics(
    y_true: Iterable[float] | None = None,
    lo: Iterable[float] | None = None,
    hi: Iterable[float] | None = None,
    pvalues: Iterable[float] | None = None,
    rejected: Iterable[bool] | None = None,
    true_active: Iterable[int] | None = None,
    p: int | None = None,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Predictive interval and feature-selection FDR diagnostics."""
    out: dict[str, float] = {}
    if y_true is not None and lo is not None and hi is not None:
        out.update(coverage_width(_to_1d(y_true, float), _to_1d(lo, float), _to_1d(hi, float)))
        out["interval_target"] = float(1.0 - alpha)

    if pvalues is not None or rejected is not None:
        if rejected is None:
            rej = _to_1d(pvalues, float) <= float(alpha)
        else:
            rej = np.asarray(rejected, dtype=bool).reshape(-1)
        if p is None:
            p = int(rej.size)
        active_iter = [] if true_active is None else true_active
        true_set = set(int(i) for i in active_iter if 0 <= int(i) < int(p))
        null = np.ones(int(p), dtype=bool)
        for i in true_set:
            null[i] = False
        rej = rej[: int(p)]
        null_rej = rej & null[: rej.size]
        n_rejected = int(rej.sum())
        out["n_rejected"] = float(n_rejected)
        out["null_fpr"] = float(null_rej.sum() / max(1, int(null[: rej.size].sum())))
        out["empirical_fdr"] = float(null_rej.sum() / max(1, n_rejected))
    return out


def metric_rows(
    method: str,
    scenario: str,
    seed: int | str,
    metric_group: str,
    metrics: dict[str, Any],
    source: str,
) -> list[MetricRow]:
    rows = []
    for metric, value in sorted(metrics.items()):
        val = _finite_float(value)
        if val is None:
            continue
        rows.append(
            {
                "method": str(method),
                "scenario": str(scenario),
                "seed": str(seed),
                "metric_group": str(metric_group),
                "metric": str(metric),
                "value": val,
                "source": str(source),
            }
        )
    return rows


def summarize_rows(rows: list[MetricRow]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    sources: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in rows:
        val = _finite_float(row.get("value"))
        if val is None:
            continue
        key = (str(row["method"]), str(row["metric_group"]), str(row["metric"]))
        grouped[key].append(val)
        sources[key].add(str(row.get("source", "")))

    summary = []
    for (method, group, metric), values in sorted(grouped.items()):
        arr = np.asarray(values, dtype=float)
        summary.append(
            {
                "method": method,
                "metric_group": group,
                "metric": metric,
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
                "n": int(arr.size),
                "sources": sorted(s for s in sources[(method, group, metric)] if s),
            }
        )
    return summary


def rows_from_full_benchmark(full_bench_dir: Path) -> list[MetricRow]:
    path = full_bench_dir / "results.json"
    records = json.loads(path.read_text())
    rows: list[MetricRow] = []
    for record in records:
        selection = record.get("selection") or {}
        metrics = {k: v for k, v in selection.items() if _finite_float(v) is not None}
        if not metrics:
            continue
        scenario = f"{record.get('suite', 'unknown')}/{record.get('dataset', 'unknown')}"
        rows.extend(
            metric_rows(
                method=record.get("name", "unknown"),
                scenario=scenario,
                seed=record.get("seed", "unknown"),
                metric_group="active_recovery",
                metrics=metrics,
                source=str(path),
            )
        )
    return rows


def rows_from_truth_recovery(path_or_dir: Path) -> list[MetricRow]:
    path = path_or_dir / "truth_recovery_psi.json" if path_or_dir.is_dir() else path_or_dir
    records = json.loads(path.read_text())
    rows: list[MetricRow] = []
    for record in records:
        ci_low = _finite_float(record.get("ci_low"))
        ci_high = _finite_float(record.get("ci_high"))
        bias = _finite_float(record.get("bias"))
        metrics = {
            "signed_bias": bias,
            "abs_bias": abs(bias) if bias is not None else float("nan"),
            "covered": float(bool(record.get("covered"))),
            "ci_width": (ci_high - ci_low) if ci_low is not None and ci_high is not None else float("nan"),
        }
        rows.extend(
            metric_rows(
                method=record.get("method", "unknown"),
                scenario=record.get("scenario", "unknown"),
                seed=record.get("seed", "unknown"),
                metric_group="mixture_effect_psi",
                metrics=metrics,
                source=str(path),
            )
        )
    return rows


def rows_from_interaction_recovery(path_or_dir: Path) -> list[MetricRow]:
    path = path_or_dir / "interaction_recovery.json" if path_or_dir.is_dir() else path_or_dir
    records = json.loads(path.read_text())
    rows: list[MetricRow] = []
    for record in records:
        scores = record.get("scores") or {}
        true_pairs = record.get("true_pairs") or []
        metrics = interaction_recovery_metrics(true_pairs=true_pairs, pair_scores=scores)
        rows.extend(
            metric_rows(
                method=record.get("method", "unknown"),
                scenario=record.get("scenario", "unknown"),
                seed=record.get("seed", "unknown"),
                metric_group="interaction_recovery",
                metrics=metrics,
                source=str(path),
            )
        )
    return rows


def _true_response_from_truth(X: np.ndarray, truth: dict[str, Any]) -> np.ndarray:
    beta_linear = _to_1d(truth.get("beta_linear", []), float)
    beta_quadratic = _to_1d(truth.get("beta_quadratic", []), float)
    y = X @ beta_linear
    if np.any(beta_quadratic != 0):
        y = y + (X**2 - 1.0) @ beta_quadratic
    for pair, theta in zip(truth.get("interaction_pairs", []), truth.get("interaction_thetas", [])):
        i, j = int(pair[0]), int(pair[1])
        y = y + float(theta) * X[:, i] * X[:, j]
    return y


def _dose_curve(data: dict[str, Any], feature_idx: int, grid: np.ndarray) -> np.ndarray:
    X = np.asarray(data["all"]["X"], dtype=float)
    truth = data["truth"]
    out = []
    for value in grid:
        X_mod = X.copy()
        X_mod[:, feature_idx] = value
        out.append(float(np.mean(_true_response_from_truth(X_mod, truth))))
    return np.asarray(out, dtype=float)


def rows_from_synthetic_demo(seeds: Iterable[int], scenarios: Iterable[str]) -> list[MetricRow]:
    """Generate deterministic metric rows without fitting any predictive model."""
    scenario_cfg = {
        "easy": dict(n=240, p=8, q=4, n_active=3, rho_within=0.35, rho_between=0.05, noise_sd=0.8),
        "hard": dict(n=280, p=10, q=4, n_active=4, rho_within=0.60, rho_between=0.18, noise_sd=1.2),
        "sparse": dict(n=260, p=12, q=4, n_active=2, rho_within=0.50, rho_between=0.12, noise_sd=1.0),
    }
    rows: list[MetricRow] = []
    for scenario in scenarios:
        cfg = scenario_cfg.get(scenario)
        if cfg is None:
            raise ValueError(f"unknown synthetic demo scenario: {scenario}")
        for seed in seeds:
            data = simulate_nhanes_like(NhanesLikeConfig(seed=int(seed), **cfg))
            truth = data["truth"]
            p = int(data["all"]["X"].shape[1])
            vectors = truth_vectors_from_simulator_truth(truth, p=p)
            true_importance = vectors["true_importance"]
            true_signed = vectors["true_signed"]
            active = vectors["active_idx"]
            rng = np.random.default_rng(10_000 + int(seed))

            methods = {
                "truth_oracle": {
                    "importance": true_importance,
                    "signed": true_signed,
                    "selected": active,
                    "noise": 0.0,
                },
                "noisy_surrogate": {
                    "importance": np.clip(true_importance + rng.normal(0, 0.20, size=p), 0, None),
                    "signed": true_signed + rng.normal(0, 0.25, size=p),
                    "selected": _top_k_indices(true_importance + rng.normal(0, 0.30, size=p), len(active)),
                    "noise": 0.12,
                },
                "null_screen": {
                    "importance": rng.uniform(0, 1, size=p),
                    "signed": rng.normal(0, 1, size=p),
                    "selected": _top_k_indices(rng.uniform(0, 1, size=p), len(active)),
                    "noise": 0.45,
                },
            }

            true_pair_signs = {
                _normalize_pair(pair): float(theta)
                for pair, theta in zip(truth.get("interaction_pairs", []), truth.get("interaction_thetas", []))
            }
            all_pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
            true_pairs = list(true_pair_signs)
            true_pair_scores = {pair: abs(true_pair_signs.get(pair, 0.0)) for pair in all_pairs}
            feature_idx = int(active[0]) if len(active) else 0
            grid = np.linspace(-1.5, 1.5, 13)
            true_curve = _dose_curve(data, feature_idx, grid)
            y_true = np.asarray(data["test"]["y"], dtype=float)

            for method, payload in methods.items():
                importance = np.asarray(payload["importance"], dtype=float)
                signed = np.asarray(payload["signed"], dtype=float)
                selected = sorted(int(i) for i in payload["selected"])
                noise = float(payload["noise"])

                rows.extend(
                    metric_rows(
                        method,
                        scenario,
                        seed,
                        "active_recovery",
                        active_recovery_metrics(active, importance=importance, selected=selected, p=p),
                        "synthetic_demo",
                    )
                )
                rows.extend(
                    metric_rows(
                        method,
                        scenario,
                        seed,
                        "importance_fidelity",
                        importance_fidelity_metrics(true_importance, importance),
                        "synthetic_demo",
                    )
                )
                rows.extend(
                    metric_rows(
                        method,
                        scenario,
                        seed,
                        "direction_fidelity",
                        direction_fidelity_metrics(true_signed, signed, active),
                        "synthetic_demo",
                    )
                )

                pair_scores = {
                    pair: max(0.0, true_pair_scores[pair] + rng.normal(0, noise))
                    for pair in all_pairs
                }
                estimated_pair_signs = {
                    pair: true_pair_signs.get(pair, rng.normal(0, 1)) + rng.normal(0, noise)
                    for pair in all_pairs
                }
                rows.extend(
                    metric_rows(
                        method,
                        scenario,
                        seed,
                        "interaction_recovery",
                        interaction_recovery_metrics(
                            true_pairs=true_pairs,
                            pair_scores=pair_scores,
                            true_signs=true_pair_signs,
                            estimated_signs=estimated_pair_signs,
                        ),
                        "synthetic_demo",
                    )
                )

                estimated_curve = true_curve + rng.normal(0, noise, size=true_curve.size)
                rows.extend(
                    metric_rows(
                        method,
                        scenario,
                        seed,
                        "dose_response_fidelity",
                        dose_response_fidelity_metrics(grid, true_curve, grid, estimated_curve),
                        "synthetic_demo",
                    )
                )

                lo = y_true - 1.96 * (0.5 + noise)
                hi = y_true + 1.96 * (0.5 + noise)
                pvalues = np.full(p, 0.8)
                pvalues[active] = 0.005 if method != "null_screen" else 0.2
                if method == "noisy_surrogate" and p > 0:
                    pvalues[int(rng.integers(0, p))] = 0.01
                rows.extend(
                    metric_rows(
                        method,
                        scenario,
                        seed,
                        "uncertainty_calibration",
                        uncertainty_calibration_metrics(
                            y_true=y_true,
                            lo=lo,
                            hi=hi,
                            pvalues=pvalues,
                            true_active=active,
                            p=p,
                            alpha=0.05,
                        ),
                        "synthetic_demo",
                    )
                )
    return rows


def write_markdown_report(summary: list[dict[str, Any]], rows: list[MetricRow], out_path: Path) -> None:
    sources = sorted({str(row.get("source", "")) for row in rows if row.get("source")})
    lines = [
        "# DeepMix-ICL Interpretability Benchmark",
        "",
        "This report evaluates interpretability quality directly. It is not a claim that DeepMix-ICL is a better general predictor than TabPFN.",
        "",
        "Supported manuscript framing: DeepMix-ICL should be described as a TabPFN-class prediction pipeline with additional mixture-analysis outputs when the metrics below are sourced from fitted benchmark artifacts.",
        "",
        "## Sources",
        "",
    ]
    for source in sources:
        lines.append(f"- `{source}`")
    if not sources:
        lines.append("- No source paths recorded.")

    lines.extend(
        [
            "",
            "## Summary Metrics",
            "",
            "| Method | Group | Metric | Mean | SD | n |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for item in summary:
        lines.append(
            "| {method} | {group} | {metric} | {mean:.4f} | {std:.4f} | {n} |".format(
                method=item["method"],
                group=item["metric_group"],
                metric=item["metric"],
                mean=float(item["mean"]),
                std=float(item["std"]),
                n=int(item["n"]),
            )
        )

    deepmix = [
        item
        for item in summary
        if item["method"] == "deepmix_icl"
        and item["metric"] in {"f1", "auroc_selection", "auprc_selection", "abs_bias", "covered", "ci_width", "auroc", "auprc"}
    ]
    if deepmix:
        lines.extend(["", "## DeepMix-ICL Claim-Relevant Extract", ""])
        for item in deepmix:
            lines.append(
                "- `{group}/{metric}`: mean {mean:.4f} (SD {std:.4f}, n={n})".format(
                    group=item["metric_group"],
                    metric=item["metric"],
                    mean=float(item["mean"]),
                    std=float(item["std"]),
                    n=int(item["n"]),
                )
            )

    lines.extend(
        [
            "",
            "## Interpretation Boundary",
            "",
            "- Ground-truth recovery metrics support interpretability claims only for synthetic or semi-synthetic sources with known truth.",
            "- Real-data outputs can support plausibility, stability, and reporting usability, but not causal correctness.",
            "- Surrogate baselines remain surrogate baselines unless a canonical implementation bridge is explicitly run and verified.",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n")


def write_outputs(rows: list[MetricRow], out_dir: Path, command: str | None = None) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_rows(rows)
    rows_path = out_dir / "interpretability_rows.json"
    summary_path = out_dir / "interpretability_summary.json"
    report_path = out_dir / "INTERPRETABILITY_BENCHMARK.md"
    rows_path.write_text(json.dumps(_jsonable(rows), indent=2))
    summary_path.write_text(json.dumps(_jsonable(summary), indent=2))
    write_markdown_report(summary, rows, report_path)
    paths = {"rows": rows_path, "summary": summary_path, "report": report_path}
    if command:
        source_path = out_dir / "INTERPRETABILITY_BENCHMARK.source"
        source_path.write_text(command.rstrip() + "\n")
        paths["source"] = source_path
    return paths


def _parse_csv_ints(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def _parse_csv_strings(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/interpretability_benchmark")
    parser.add_argument("--from-full-bench", type=Path, default=None)
    parser.add_argument("--from-truth-recovery", type=Path, default=None)
    parser.add_argument("--from-interaction-recovery", type=Path, default=None)
    parser.add_argument("--synthetic-demo", action="store_true")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--scenarios", default="easy,hard")
    args = parser.parse_args()

    rows: list[MetricRow] = []
    if args.from_full_bench is not None:
        rows.extend(rows_from_full_benchmark(args.from_full_bench))
    if args.from_truth_recovery is not None:
        rows.extend(rows_from_truth_recovery(args.from_truth_recovery))
    if args.from_interaction_recovery is not None:
        rows.extend(rows_from_interaction_recovery(args.from_interaction_recovery))
    if args.synthetic_demo:
        rows.extend(rows_from_synthetic_demo(_parse_csv_ints(args.seeds), _parse_csv_strings(args.scenarios)))
    if not rows:
        raise SystemExit(
            "No benchmark rows were produced. Provide --from-full-bench, "
            "--from-truth-recovery, --from-interaction-recovery, or --synthetic-demo."
        )

    command = "python " + " ".join(shlex.quote(arg) for arg in sys.argv)
    paths = write_outputs(rows, Path(args.out), command=command)
    print(f"Wrote {len(rows)} metric rows")
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
