"""Beginner-readable mixture interpretation cards.

The objects here intentionally separate predictive screening evidence from
formal epidemiologic inference.  Component cards can be FDR-supported when
BH-adjusted predictive permutation evidence is available.  Pair cards are
ranked interaction-priority signals unless a future caller supplies a formal
pairwise null.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np


PredictFn = Callable[[np.ndarray, np.ndarray | None], np.ndarray]


def pairwise_synergy_screen(
    predict_fn: PredictFn,
    X: np.ndarray,
    C: np.ndarray | None = None,
    *,
    candidate_indices: list[int] | np.ndarray | None = None,
    names: list[str] | None = None,
    grid_size: int = 8,
    max_pairs: int | None = None,
) -> dict[str, Any]:
    """Rank candidate exposure pairs by a Friedman's-H-style interaction score.

    This is a descriptive predictive surface screen.  It does not produce a
    pairwise p-value, so downstream wording must call the pairs "priority" or
    "screen-positive" rather than formally significant.
    """

    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D; got shape {X.shape}")
    n, p = X.shape
    if n == 0 or p < 2:
        return {"pairs": [], "score_type": "friedman_h2", "grid_size": int(grid_size)}

    if C is not None:
        C = np.asarray(C, dtype=np.float32)
        if C.ndim != 2 or C.shape[0] != n:
            raise ValueError(f"C must be 2-D with n={n} rows; got shape {C.shape}")

    if candidate_indices is None:
        idx = list(range(p))
    else:
        idx = sorted({int(i) for i in candidate_indices if 0 <= int(i) < p})
    if len(idx) < 2:
        return {"pairs": [], "score_type": "friedman_h2", "grid_size": int(grid_size)}

    if names is None:
        names = [f"X{i+1:02d}" for i in range(p)]

    rows = []
    for i, j in combinations(idx, 2):
        score = _friedman_h2_pair(predict_fn, X, C, i, j, grid_size=grid_size)
        rows.append(
            {
                "i": int(i),
                "j": int(j),
                "indices": [int(i), int(j)],
                "exposures": [names[i], names[j]],
                "score": float(score),
                "score_type": "friedman_h2",
            }
        )
    rows.sort(key=lambda r: (-r["score"], r["i"], r["j"]))
    if max_pairs is not None:
        rows = rows[: max(0, int(max_pairs))]
    return {"pairs": rows, "score_type": "friedman_h2", "grid_size": int(grid_size)}


def mixture_insight_cards(
    weights: Mapping[str, Any],
    *,
    pvalues: Mapping[str, Any] | None = None,
    interaction_screen: Mapping[str, Any] | None = None,
    names: list[str] | None = None,
    top_k: int = 6,
    top_pairs: int = 5,
    gate_threshold: float = 0.5,
    freq_threshold: float = 0.5,
) -> dict[str, Any]:
    """Convert DeepMix outputs into researcher-facing interpretation cards."""

    gate_mean = np.asarray(weights["gate_mean"], dtype=float).reshape(-1)
    p = len(gate_mean)
    if p == 0:
        raise ValueError("weights['gate_mean'] must contain at least one exposure")
    if names is None:
        names = [f"X{i+1:02d}" for i in range(p)]
    if len(names) != p:
        raise ValueError(f"names must have length {p}; got {len(names)}")

    selection_freq = _array_or_default(weights, "selection_freq", p, 0.0)
    importance = _array_or_default(weights, "importance", p, gate_mean * selection_freq)
    selected = _bool_array_or_default(weights, "selected", p, False)
    ci_lower = _array_or_default(weights, "ci_lower", p, np.nan)
    ci_upper = _array_or_default(weights, "ci_upper", p, np.nan)

    qvals = None
    rejected = np.zeros(p, dtype=bool)
    fdr_alpha = None
    if pvalues is not None and "pvalue_bh" in pvalues:
        qvals = np.asarray(pvalues["pvalue_bh"], dtype=float).reshape(-1)
        if len(qvals) != p:
            raise ValueError(f"pvalue_bh must have length {p}; got {len(qvals)}")
        fdr_alpha = float(pvalues.get("fdr_alpha", 0.05))
        if "rejected" in pvalues:
            rejected = np.asarray(pvalues["rejected"], dtype=bool).reshape(-1)
        else:
            rejected = qvals <= fdr_alpha

    order = np.argsort(-importance)
    component_cards = []
    for rank, j in enumerate(order[: max(1, int(top_k))], start=1):
        j = int(j)
        gate_supported = bool(selected[j]) or (
            gate_mean[j] >= gate_threshold and selection_freq[j] >= freq_threshold
        )
        fdr_supported = bool(rejected[j])
        evidence = _component_evidence(gate_supported, fdr_supported)
        q_value = None if qvals is None or not np.isfinite(qvals[j]) else float(qvals[j])
        component_cards.append(
            {
                "rank": rank,
                "exposure": names[j],
                "index": j,
                "evidence": evidence,
                "gate_supported": gate_supported,
                "fdr_supported": fdr_supported,
                "gate_mean": float(gate_mean[j]),
                "selection_freq": float(selection_freq[j]),
                "importance": float(importance[j]),
                "q_value": q_value,
                "gate_ci": _ci_to_list(ci_lower[j], ci_upper[j]),
                "plain_language": _component_sentence(
                    names[j], evidence, gate_supported, fdr_supported, q_value
                ),
            }
        )

    component_by_index = {card["index"]: card for card in component_cards}
    pair_cards = []
    pair_rows = []
    if interaction_screen is not None:
        pair_rows = list(interaction_screen.get("pairs", []))
    for rank, row in enumerate(pair_rows[: max(0, int(top_pairs))], start=1):
        i, j = int(row["i"]), int(row["j"])
        left = component_by_index.get(i)
        right = component_by_index.get(j)
        left_supported = _index_supported(i, selected, rejected, gate_mean, selection_freq, gate_threshold, freq_threshold)
        right_supported = _index_supported(j, selected, rejected, gate_mean, selection_freq, gate_threshold, freq_threshold)
        evidence = _pair_evidence(left_supported, right_supported)
        exposures = list(row.get("exposures", [names[i], names[j]]))
        pair_cards.append(
            {
                "rank": rank,
                "exposures": exposures,
                "indices": [i, j],
                "evidence": evidence,
                "score": float(row["score"]),
                "score_type": str(row.get("score_type", "friedman_h2")),
                "component_evidence": [
                    left["evidence"] if left is not None else _component_evidence(
                        _index_gate_supported(i, selected, gate_mean, selection_freq, gate_threshold, freq_threshold),
                        bool(rejected[i]),
                    ),
                    right["evidence"] if right is not None else _component_evidence(
                        _index_gate_supported(j, selected, gate_mean, selection_freq, gate_threshold, freq_threshold),
                        bool(rejected[j]),
                    ),
                ],
                "plain_language": _pair_sentence(exposures, evidence, float(row["score"])),
            }
        )

    headline = _headline(component_cards, pair_cards)
    limitations = [
        "These cards summarize predictive mixture evidence, not causal chemical effects.",
        "Component FDR support comes from BH-adjusted predictive importance when p-values are supplied.",
        "Pair cards are interaction-priority screens; they are not formal pairwise significance tests.",
    ]
    return {
        "headline": headline,
        "component_cards": component_cards,
        "pair_cards": pair_cards,
        "limitations": limitations,
        "settings": {
            "top_k": int(top_k),
            "top_pairs": int(top_pairs),
            "gate_threshold": float(gate_threshold),
            "freq_threshold": float(freq_threshold),
            "fdr_alpha": fdr_alpha,
        },
    }


def write_insight_cards_markdown(insights: Mapping[str, Any], out_path: str | Path) -> None:
    """Write interpretation cards as a compact Markdown report."""

    lines = ["# Mixture Insight Cards", "", str(insights.get("headline", "")), ""]
    lines.extend(["## Component Signals", ""])
    for card in insights.get("component_cards", []):
        q = card.get("q_value")
        q_text = "NA" if q is None else f"{q:.3g}"
        lines.append(
            f"- {card['rank']}. {card['exposure']} [{card['evidence']}]: "
            f"gate={card['gate_mean']:.3f}, freq={card['selection_freq']:.2f}, "
            f"q={q_text}. {card['plain_language']}"
        )
    lines.extend(["", "## Mixture Combinations", ""])
    pair_cards = list(insights.get("pair_cards", []))
    if pair_cards:
        for card in pair_cards:
            pair = " + ".join(card["exposures"])
            lines.append(
                f"- {card['rank']}. {pair} [{card['evidence']}]: "
                f"{card['score_type']}={card['score']:.3f}. {card['plain_language']}"
            )
    else:
        lines.append("- No pairwise interaction screen was supplied.")
    lines.extend(["", "## Interpretation Limits", ""])
    for item in insights.get("limitations", []):
        lines.append(f"- {item}")
    Path(out_path).write_text("\n".join(lines) + "\n")


def _friedman_h2_pair(
    predict_fn: PredictFn,
    X: np.ndarray,
    C: np.ndarray | None,
    i: int,
    j: int,
    *,
    grid_size: int,
) -> float:
    x_ref = np.median(X, axis=0)
    gi = np.linspace(np.quantile(X[:, i], 0.02), np.quantile(X[:, i], 0.98), grid_size)
    gj = np.linspace(np.quantile(X[:, j], 0.02), np.quantile(X[:, j], 0.98), grid_size)
    grid_i, grid_j = np.meshgrid(gi, gj, indexing="ij")
    n_grid = grid_size * grid_size
    x_grid = np.tile(x_ref, (n_grid, 1)).astype(np.float32)
    x_grid[:, i] = grid_i.reshape(-1)
    x_grid[:, j] = grid_j.reshape(-1)

    c_grid = None
    if C is not None and C.size > 0:
        c_med = np.median(C, axis=0, keepdims=True)
        c_grid = np.tile(c_med, (n_grid, 1)).astype(np.float32)

    y_full = np.asarray(predict_fn(x_grid, c_grid), dtype=float).reshape(grid_size, grid_size)
    y_i = y_full.mean(axis=1, keepdims=True)
    y_j = y_full.mean(axis=0, keepdims=True)
    y_0 = float(y_full.mean())
    interaction = y_full - y_i - y_j + y_0
    denom = float(np.var(y_full))
    if denom <= 1e-12:
        return 0.0
    return max(0.0, min(1.0, float(np.var(interaction) / denom)))


def _array_or_default(weights: Mapping[str, Any], key: str, p: int, default: Any) -> np.ndarray:
    if key not in weights:
        return np.full(p, default, dtype=float)
    arr = np.asarray(weights[key], dtype=float).reshape(-1)
    if len(arr) != p:
        raise ValueError(f"weights[{key!r}] must have length {p}; got {len(arr)}")
    return arr


def _bool_array_or_default(weights: Mapping[str, Any], key: str, p: int, default: bool) -> np.ndarray:
    if key not in weights:
        return np.full(p, default, dtype=bool)
    arr = np.asarray(weights[key], dtype=bool).reshape(-1)
    if len(arr) != p:
        raise ValueError(f"weights[{key!r}] must have length {p}; got {len(arr)}")
    return arr


def _ci_to_list(lo: float, hi: float) -> list[float] | None:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return None
    return [float(lo), float(hi)]


def _component_evidence(gate_supported: bool, fdr_supported: bool) -> str:
    if gate_supported and fdr_supported:
        return "high_component_signal"
    if fdr_supported:
        return "fdr_supported_component"
    if gate_supported:
        return "gate_supported_component"
    return "exploratory_component"


def _pair_evidence(left_supported: bool, right_supported: bool) -> str:
    if left_supported and right_supported:
        return "high_priority_combination"
    if left_supported or right_supported:
        return "moderate_priority_combination"
    return "exploratory_combination"


def _index_gate_supported(
    idx: int,
    selected: np.ndarray,
    gate_mean: np.ndarray,
    selection_freq: np.ndarray,
    gate_threshold: float,
    freq_threshold: float,
) -> bool:
    return bool(selected[idx]) or (
        gate_mean[idx] >= gate_threshold and selection_freq[idx] >= freq_threshold
    )


def _index_supported(
    idx: int,
    selected: np.ndarray,
    rejected: np.ndarray,
    gate_mean: np.ndarray,
    selection_freq: np.ndarray,
    gate_threshold: float,
    freq_threshold: float,
) -> bool:
    return bool(rejected[idx]) or _index_gate_supported(
        idx, selected, gate_mean, selection_freq, gate_threshold, freq_threshold
    )


def _component_sentence(
    name: str,
    evidence: str,
    gate_supported: bool,
    fdr_supported: bool,
    q_value: float | None,
) -> str:
    q_text = "" if q_value is None else f" (BH q={q_value:.3g})"
    if evidence == "high_component_signal":
        return (
            f"{name} is a high-priority exposure: both the trained gate and "
            f"BH-adjusted predictive screen support it{q_text}."
        )
    if fdr_supported:
        return f"{name} is supported by the BH-adjusted predictive screen{q_text}."
    if gate_supported:
        return f"{name} is repeatedly selected by the trained gate ensemble."
    return f"{name} is shown for context because it ranks highly, but evidence is exploratory."


def _pair_sentence(exposures: list[str], evidence: str, score: float) -> str:
    pair = " + ".join(exposures)
    if evidence == "high_priority_combination":
        return (
            f"{pair} is a priority mixture combination: both components have "
            f"support and the predictive surface shows interaction structure."
        )
    if evidence == "moderate_priority_combination":
        return (
            f"{pair} is a follow-up combination: one component is supported and "
            f"the pair has a visible predictive interaction score ({score:.3f})."
        )
    return (
        f"{pair} has a visible predictive interaction score ({score:.3f}), "
        "but component-level evidence is exploratory."
    )


def _headline(component_cards: list[dict[str, Any]], pair_cards: list[dict[str, Any]]) -> str:
    high_components = [c["exposure"] for c in component_cards if c["evidence"] == "high_component_signal"]
    high_pairs = [p["exposures"] for p in pair_cards if p["evidence"] == "high_priority_combination"]
    if high_pairs:
        pair = " + ".join(high_pairs[0])
        return f"Primary mixture signal: {pair} is the strongest supported combination."
    if high_components:
        joined = ", ".join(high_components[:3])
        return f"Primary mixture signal: {joined} are the strongest supported components."
    if component_cards:
        return f"Exploratory mixture signal: {component_cards[0]['exposure']} ranks highest, but support is limited."
    return "No mixture signal could be summarized from the supplied outputs."
