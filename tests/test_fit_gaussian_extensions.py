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


def _make_entity_csv(path: Path, *, n_entities: int = 30, reps: int = 3, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    n = int(n_entities) * int(reps)
    entity = np.repeat(np.arange(int(n_entities)), int(reps))
    x1 = rng.normal(size=n) + 0.01 * entity
    x2 = rng.normal(size=n)
    c1 = rng.normal(size=n)
    y = 0.9 * x1 - 0.3 * x2 + 0.4 * c1 + rng.normal(scale=0.3, size=n)
    df = pd.DataFrame(
        {
            "ID": entity,
            "Y": y,
            "X1": x1,
            "X2": x2,
            "C1": c1,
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


def test_group_leakage_guard_and_stacking_group_split(tmp_path: Path):
    csv_path = _make_entity_csv(tmp_path / "entity.csv")
    report = fit_gaussian_tabular(
        data_path=csv_path,
        outcome="Y",
        exposures=["X1", "X2"],
        confounders=["C1"],
        interactions=False,
        standardize=True,
        dropna=True,
        seed=7,
        epochs=1,
        lr=1e-3,
        batch_size=32,
        model_arch="imn",
        hidden_dim=16,
        include_shap=False,
        entity_id_col="ID",
        strict_no_leakage=True,
        stacking_enable=True,
        stacking_folds=4,
        stacking_include_deepmix=False,
        deepmix_ensemble_members=2,
        deepmix_model_soup=True,
    )
    assert report["leakage_guard"]["split_method"] == "group_by_entity"
    assert report["leakage_guard"]["entity_overlap_train_test"] == 0
    assert report["deepmix_train"]["stacking"]["enabled"] is True
    assert report["deepmix_train"]["stacking"]["split_method"] == "group_by_entity"
    assert "deepmix_ensemble" in report["metrics"]
    assert "deepmix_soup" in report["metrics"]


def test_strict_external_pretrain_requires_entity_id(tmp_path: Path):
    csv_path = _make_tiny_csv(tmp_path / "main.csv", n=80, seed=11)
    ext_path = _make_tiny_csv(tmp_path / "ext.csv", n=60, seed=12)
    with pytest.raises(ValueError, match="requires entity_id_col"):
        fit_gaussian_tabular(
            data_path=csv_path,
            outcome="Y",
            exposures=["X1", "X2", "X3"],
            confounders=["C1", "C2"],
            interactions=False,
            standardize=True,
            dropna=True,
            seed=3,
            epochs=1,
            lr=1e-3,
            batch_size=32,
            model_arch="imn",
            hidden_dim=16,
            include_shap=False,
            strict_no_leakage=True,
            external_pretrain_paths=[ext_path],
            pretrain_epochs=1,
        )
