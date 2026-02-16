"""Tests for core 4-way comparison helpers in CLI."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from deepmix._cli import _core4_comparison_rows, _write_core4_comparison_artifacts


def _fake_report() -> dict:
    return {
        "metrics": {
            "deepmix": {"mse_test": 0.80, "train_time_sec": 1.1},
            "ols": {"mse_test": 0.95, "train_time_sec": 0.01},
            "qgcomp": {"mse_test": 0.88, "train_time_sec": 0.02},
            "wqs": {"mse_test": 0.91, "train_time_sec": 0.03},
        }
    }


def test_core4_comparison_rows_basic():
    rows = _core4_comparison_rows(_fake_report())
    assert [r["model"] for r in rows] == ["deepmix", "qgcomp", "wqs", "ols"]
    assert rows[0]["rank"] == 1
    assert rows[0]["delta_vs_best"] == 0.0
    assert rows[-1]["rank"] == 4
    assert rows[-1]["delta_vs_best"] > 0.0


def test_core4_comparison_rows_missing_model_raises():
    rep = _fake_report()
    rep["metrics"].pop("wqs")
    with pytest.raises(RuntimeError, match="Core 4-way comparison requires all models"):
        _core4_comparison_rows(rep)


def test_write_core4_comparison_artifacts(tmp_path: Path):
    outputs = _write_core4_comparison_artifacts(
        report=_fake_report(),
        out_dir=tmp_path,
        prefix="cmp",
    )
    p_csv = Path(outputs["comparison_csv"])
    p_md = Path(outputs["comparison_md"])
    assert p_csv.exists()
    assert p_md.exists()
    df = pd.read_csv(p_csv)
    assert set(df["model"].tolist()) == {"deepmix", "ols", "qgcomp", "wqs"}
