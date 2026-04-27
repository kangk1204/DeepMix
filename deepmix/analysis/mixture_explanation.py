"""Structured, JSON-ready mixture explanation helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np


PredictFn = Callable[[np.ndarray, np.ndarray | None], np.ndarray]


def to_jsonable(value: Any) -> Any:
    """Convert numpy-rich explanation objects to plain JSON-compatible values."""
    if isinstance(value, np.ndarray):
        return [to_jsonable(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


def dose_response_from_predict_fn(
    predict_fn: PredictFn,
    X: np.ndarray,
    C: np.ndarray | None,
    feature_idx: int,
    *,
    n_points: int = 25,
    n_bootstrap: int = 100,
    seed: int = 0,
) -> dict[str, Any]:
    """Marginal dose-response curve for the deployed predictor.

    For each grid value, replace one exposure in every observed row and average
    predictions over the conditioning population. Bootstrap indices are shared
    across grid points, which yields a functional row-bootstrap band.
    """
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D; got shape {X.shape}")
    n, p = X.shape
    if not 0 <= int(feature_idx) < p:
        raise ValueError(f"feature_idx must be in [0, {p}); got {feature_idx}")
    if C is not None:
        C = np.asarray(C, dtype=np.float32)
        if C.ndim != 2 or C.shape[0] != n:
            raise ValueError(f"C must be 2-D with n={n} rows; got shape {C.shape}")

    lo, hi = np.percentile(X[:, feature_idx], [2.5, 97.5])
    grid = np.linspace(lo, hi, int(n_points), dtype=np.float32)
    curve = np.empty(len(grid), dtype=float)
    spread = np.empty(len(grid), dtype=float)

    rng = np.random.default_rng(seed)
    n_bootstrap = max(0, int(n_bootstrap))
    boot_curves = np.empty((n_bootstrap, len(grid)), dtype=float) if n_bootstrap else None
    boot_idx = rng.integers(0, n, size=(n_bootstrap, n)) if n_bootstrap else None

    for k, value in enumerate(grid):
        X_mod = X.copy()
        X_mod[:, feature_idx] = value
        pred = np.asarray(predict_fn(X_mod, C), dtype=float).reshape(-1)
        curve[k] = float(pred.mean())
        spread[k] = float(pred.std(ddof=1)) if pred.size > 1 else 0.0
        if boot_curves is not None and boot_idx is not None:
            for b in range(n_bootstrap):
                boot_curves[b, k] = float(pred[boot_idx[b]].mean())

    if boot_curves is not None:
        ci_low = np.percentile(boot_curves, 2.5, axis=0)
        ci_high = np.percentile(boot_curves, 97.5, axis=0)
    else:
        ci_low = None
        ci_high = None

    return {
        "feature_idx": int(feature_idx),
        "grid": grid,
        "response_mean": curve,
        "response_spread_across_rows": spread,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "direction": curve_direction(grid, curve),
        "n_bootstrap": int(n_bootstrap),
    }


def curve_direction(grid: np.ndarray, response: np.ndarray, eps: float = 1e-9) -> dict[str, Any]:
    """Summarize the signed and monotonic direction of a response curve."""
    grid = np.asarray(grid, dtype=float).reshape(-1)
    response = np.asarray(response, dtype=float).reshape(-1)
    if grid.size != response.size or grid.size < 2:
        return {
            "label": "unknown",
            "slope": float("nan"),
            "delta": float("nan"),
            "monotonicity_violations": 0,
        }
    order = np.argsort(grid)
    x = grid[order]
    y = response[order]
    slope = float(np.polyfit(x, y, deg=1)[0]) if np.std(x) > 0 else float("nan")
    delta = float(y[-1] - y[0])
    if delta > eps:
        label = "positive"
        violations = int(np.sum(np.diff(y) < -eps))
    elif delta < -eps:
        label = "negative"
        violations = int(np.sum(np.diff(y) > eps))
    else:
        label = "flat"
        violations = int(np.sum(np.abs(np.diff(y)) > eps))
    return {
        "label": label,
        "slope": slope,
        "delta": delta,
        "monotonicity_violations": violations,
    }


def write_mixture_explanation_markdown(
    explanation: Mapping[str, Any],
    out_path: str | Path,
) -> None:
    """Write a compact environmental-mixtures explanation report."""
    lines = [
        "# DeepMix Mixture Explanation",
        "",
        str(explanation.get("plain_language_summary", "")),
        "",
        "## Component Signals",
        "",
    ]
    for card in explanation.get("components", []):
        q = card.get("q_value")
        q_text = "NA" if q is None else f"{float(q):.3g}"
        direction = card.get("direction", {}).get("label", "unknown")
        lines.append(
            f"- {card['rank']}. {card['exposure']} [{card['evidence']}]: "
            f"importance={float(card['importance']):.3f}, q={q_text}, "
            f"direction={direction}. {card.get('plain_language', '')}"
        )

    lines.extend(["", "## Mixture Combinations", ""])
    pairs = list(explanation.get("pairs", []))
    if pairs:
        for card in pairs:
            pair = " + ".join(card["exposures"])
            lines.append(
                f"- {card['rank']}. {pair} [{card['evidence']}]: "
                f"{card['score_type']}={float(card['score']):.3f}. "
                f"{card.get('plain_language', '')}"
            )
    else:
        lines.append("- No pairwise interaction screen was generated.")

    lines.extend(["", "## Mixture Effects", ""])
    effects = explanation.get("mixture_effects", {})
    for name, effect in effects.items():
        if "error" in effect:
            lines.append(f"- `{name}`: not available ({effect['error']}).")
            continue
        lines.append(
            f"- `{name}`: psi={float(effect['psi_hat']):+.4f}, "
            f"95% CI [{float(effect['ci_low']):+.4f}, {float(effect['ci_high']):+.4f}]."
        )

    lines.extend(["", "## Calibration", ""])
    calibration = explanation.get("calibration", {})
    if calibration:
        for key, value in calibration.items():
            if isinstance(value, (int, float, np.floating)) and np.isfinite(float(value)):
                lines.append(f"- `{key}`: {float(value):.4f}")
            else:
                lines.append(f"- `{key}`: {value}")
    else:
        lines.append("- No validation outcome was supplied, so coverage calibration was not evaluated.")

    lines.extend(["", "## Interpretation Limits", ""])
    for item in explanation.get("limitations", []):
        lines.append(f"- {item}")

    Path(out_path).write_text("\n".join(lines) + "\n")
