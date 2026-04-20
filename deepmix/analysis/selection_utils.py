"""
Utilities for post-hoc DeepMix gate-based feature selection.

Provides alternatives to the fixed ``gate >= 0.5`` rule:

* ``select_by_knee`` — detect the "knee" in sorted gate values and select
  everything above it.
* ``select_by_topk`` — select the top-K features by gate value.
* ``select_by_threshold`` — plain thresholding (default 0.5).
* ``select_from_ensemble`` — combine mean gate, frequency, and knee detection
  to produce a robust final selection.
"""

from __future__ import annotations

import numpy as np

DEFAULT_MEMBER_GATE_THRESHOLD = 0.5
DEFAULT_ENSEMBLE_MEAN_THRESHOLD = 0.4
DEFAULT_ENSEMBLE_FREQ_THRESHOLD = 0.6


def select_by_threshold(gates: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (np.asarray(gates) >= threshold).astype(float)


def select_by_topk(gates: np.ndarray, k: int) -> np.ndarray:
    gates = np.asarray(gates)
    order = np.argsort(-gates)
    mask = np.zeros_like(gates, dtype=float)
    mask[order[: max(0, min(k, len(gates)))]] = 1.0
    return mask


def select_by_knee(gates: np.ndarray, min_threshold: float = 0.3) -> np.ndarray:
    """
    Detect knee in sorted gate values using the max-distance-to-chord
    heuristic and select everything above the knee.

    If all gates are below ``min_threshold`` the result is all zeros.
    """
    g = np.asarray(gates, dtype=float)
    if g.size <= 1:
        return (g >= min_threshold).astype(float)
    order = np.argsort(-g)
    s = g[order]  # sorted descending
    # chord from (0, s[0]) to (n-1, s[-1])
    n = len(s)
    xs = np.arange(n, dtype=float)
    x0, y0 = 0.0, float(s[0])
    x1, y1 = float(n - 1), float(s[-1])
    # perpendicular distance
    dx = x1 - x0
    dy = y1 - y0
    denom = float(np.hypot(dx, dy))
    if denom < 1e-12:
        return (g >= min_threshold).astype(float)
    dist = np.abs(dy * xs - dx * s + (x1 * y0 - y1 * x0)) / denom
    knee = int(np.argmax(dist))
    # everything at rank 0..knee is kept, rest is dropped
    mask = np.zeros_like(g, dtype=float)
    keep_idx = order[: knee + 1]
    mask[keep_idx] = 1.0
    # respect min_threshold — drop anything still below it
    mask = mask * (g >= min_threshold).astype(float)
    return mask


def select_from_ensemble(
    gates_mat: np.ndarray,
    mean_threshold: float = 0.5,
    freq_threshold: float = 0.5,
    strategy: str = "mean_and_freq",
    k: int | None = None,
) -> np.ndarray:
    """
    Select features from an ensemble gate matrix (n_members, p).

    strategy:
      "mean_and_freq": select where mean_gate >= mean_threshold AND
                       freq(gate >= 0.5) >= freq_threshold. Good default.
      "mean_or_freq":  less strict.
      "knee":          knee detection on mean gate.
      "topk":          top-k by mean gate (requires k).
    """
    gates_mat = np.asarray(gates_mat)
    mean = gates_mat.mean(axis=0)
    freq = (gates_mat >= DEFAULT_MEMBER_GATE_THRESHOLD).mean(axis=0)
    if strategy == "mean_and_freq":
        return ((mean >= mean_threshold) & (freq >= freq_threshold)).astype(float)
    if strategy == "mean_or_freq":
        return ((mean >= mean_threshold) | (freq >= freq_threshold)).astype(float)
    if strategy == "knee":
        return select_by_knee(mean)
    if strategy == "topk":
        if k is None:
            raise ValueError("strategy='topk' requires k")
        return select_by_topk(mean, k)
    raise ValueError(f"Unknown strategy {strategy!r}")
