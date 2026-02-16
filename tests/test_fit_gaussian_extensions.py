"""Unit tests for new fit_gaussian_tabular options (missing + permutation importance)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deepmix.fit.gaussian import fit_gaussian_tabular


def _make_tiny_csv(path: Path, *, n: int = 90, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    c1 = rng.normal(size=n)
    c2 = rng.integers(0, 2, size=n).astype(float)
    y = 1.2 * x1 - 0.4 * x2 + 0.3 * x3 + 0.6 * c1 + 0.2 * c2 + rng.normal(scale=0.4, size=n)

    # Inject missingness into exposures/confounders only.
    miss_idx = rng.choice(n, size=max(5, n // 8), replace=False)
    x2[miss_idx[: len(miss_idx) // 2]] = np.nan
    c1[miss_idx[len(miss_idx) // 2 :]] = np.nan

    df = pd.DataFrame(
        {
            "Y": y,
            "X1": x1,
            "X2": x2,
            "X3": x3,
            "C1": c1,
            "C2": c2,
        }
    )
    df.to_csv(path, index=False)
    return path


def test_missing_strategy_median_indicator_and_permutation(tmp_path: Path):
    csv_path = _make_tiny_csv(tmp_path / "tiny.csv")
    report = fit_gaussian_tabular(
        data_path=csv_path,
        outcome="Y",
        exposures=["X1", "X2", "X3"],
        confounders=["C1", "C2"],
        interactions=False,
        standardize=True,
        dropna=True,
        seed=42,
        epochs=2,
        lr=1e-3,
        batch_size=32,
        model_arch="imn",
        hidden_dim=16,
        include_shap=False,
        missing_strategy="median_indicator",
        importance_permutation=True,
        importance_permutation_repeats=5,
        importance_alpha=0.1,
    )
    assert report["missing"]["strategy"] == "median_indicator"
    assert report["missing"]["imputation_enabled"] is True
    assert report["explainability"]["deepmix_permutation_importance"]["enabled"] is True
    rows = report["weights"]["rows"]
    assert len(rows) == 3
    assert "deepmix_perm_pvalue" in rows[0]


def test_complete_case_with_dropna_false_raises_on_missing(tmp_path: Path):
    csv_path = _make_tiny_csv(tmp_path / "tiny_missing.csv")
    with pytest.raises(ValueError, match="missing_strategy=complete_case"):
        fit_gaussian_tabular(
            data_path=csv_path,
            outcome="Y",
            exposures=["X1", "X2", "X3"],
            confounders=["C1", "C2"],
            interactions=False,
            standardize=True,
            dropna=False,
            seed=42,
            epochs=1,
            lr=1e-3,
            batch_size=32,
            model_arch="imn",
            hidden_dim=16,
            include_shap=False,
            missing_strategy="complete_case",
            importance_permutation=False,
        )

