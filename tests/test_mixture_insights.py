from __future__ import annotations

import numpy as np

from deepmix.analysis.mixture_insights import (
    mixture_insight_cards,
    pairwise_synergy_screen,
    write_insight_cards_markdown,
)


def test_pairwise_synergy_screen_ranks_true_interaction_first() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4)).astype(np.float32)

    def predict_fn(Xq, Cq):
        return Xq[:, 0] * Xq[:, 1] + 0.05 * Xq[:, 2]

    screen = pairwise_synergy_screen(
        predict_fn,
        X,
        candidate_indices=[0, 1, 2],
        names=["Lead", "Cadmium", "Mercury", "Selenium"],
        grid_size=8,
        max_pairs=3,
    )

    top = screen["pairs"][0]
    assert top["i"] == 0
    assert top["j"] == 1
    assert top["score"] > 0.5


def test_mixture_insight_cards_make_supported_combination_readable(tmp_path) -> None:
    weights = {
        "gate_mean": np.array([0.82, 0.78, 0.12]),
        "selection_freq": np.array([0.9, 0.8, 0.1]),
        "importance": np.array([0.74, 0.62, 0.01]),
        "selected": np.array([True, True, False]),
        "ci_lower": np.array([0.70, 0.60, 0.02]),
        "ci_upper": np.array([0.93, 0.88, 0.30]),
    }
    pvalues = {
        "pvalue_bh": np.array([0.01, 0.04, 0.80]),
        "rejected": np.array([True, True, False]),
        "fdr_alpha": 0.05,
    }
    interaction_screen = {
        "pairs": [
            {
                "i": 0,
                "j": 1,
                "exposures": ["Lead", "Cadmium"],
                "score": 0.71,
                "score_type": "friedman_h2",
            }
        ]
    }

    insights = mixture_insight_cards(
        weights,
        pvalues=pvalues,
        interaction_screen=interaction_screen,
        names=["Lead", "Cadmium", "Mercury"],
    )

    assert "Lead + Cadmium" in insights["headline"]
    assert insights["component_cards"][0]["evidence"] == "high_component_signal"
    assert insights["pair_cards"][0]["evidence"] == "high_priority_combination"
    assert "predictive mixture evidence" in insights["limitations"][0]

    out = tmp_path / "cards.md"
    write_insight_cards_markdown(insights, out)
    text = out.read_text()
    assert "Mixture Insight Cards" in text
    assert "Lead + Cadmium" in text
