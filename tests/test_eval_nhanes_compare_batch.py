"""Tests for NHANES core compare batch runner."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import deepmix.eval.nhanes_compare_batch as mod


def _make_fake_run_dir(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)

    data_path = tmp_path / "case_train.csv"
    df = pd.DataFrame(
        {
            "GHB_J__LBXGH": [1.0, 1.2, 0.9, 1.1],
            "PBCD_J__LBXBPB": [0.1, 0.2, 0.15, 0.17],
            "PBCD_J__LBXBCD": [0.3, 0.4, 0.2, 0.35],
            "PBCD_J__LBXTHG": [0.05, 0.08, 0.07, 0.06],
            "DEMO_J__RIDAGEYR": [22, 35, 41, 29],
            "DEMO_J__RIAGENDR": [1, 2, 1, 2],
            "BMX_J__BMXBMI": [23.1, 27.4, 29.0, 24.2],
        }
    )
    df.to_csv(data_path, index=False)

    meta = pd.DataFrame(
        [
            {
                "scenario": "recent_JI",
                "panel": "PBCD",
                "outcome": "ghb",
                "exposure_stems": "LBXBPB;LBXBCD;LBXTHG",
                "path_train": str(data_path),
                "path_external": str(data_path),
                "panel_file_train": "PBCD_J",
                "panel_file_test": "PBCD_I",
                "outcome_file_train": "GHB_J",
                "outcome_file_test": "GHB_I",
            }
        ]
    )
    meta.to_csv(run / "panel_metadata.csv", index=False)
    return run


def test_run_nhanes_core_compare_batch_with_mocks(tmp_path: Path, monkeypatch):
    run_dir = _make_fake_run_dir(tmp_path)

    def fake_fit_gaussian_tabular(**kwargs):
        _ = kwargs
        return {
            "metrics": {
                "deepmix": {"mse_test": 0.8, "train_time_sec": 1.0},
                "ols": {"mse_test": 1.0, "train_time_sec": 0.0},
                "qgcomp": {"mse_test": 0.9, "train_time_sec": 0.0},
                "wqs": {"mse_test": 0.95, "train_time_sec": 0.0},
            }
        }

    def fake_write_interactive_report(*, report, out_path, title):
        _ = report
        _ = title
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("<html>ok</html>", encoding="utf-8")
        return p

    monkeypatch.setattr(mod, "fit_gaussian_tabular", fake_fit_gaussian_tabular)
    monkeypatch.setattr(mod, "write_interactive_report", fake_write_interactive_report)

    out_dir = tmp_path / "batch_out"
    summary = mod.run_nhanes_core_compare_batch(
        run_dir=run_dir,
        out_dir=out_dir,
        dataset_side="train",
        max_cases=1,
        include_shap=False,
        epochs=1,
    )

    assert summary["n_cases_requested"] == 1
    assert summary["n_cases_run"] == 1
    assert summary["n_cases_skipped"] == 0
    assert summary["deepmix_win_rate"] == 1.0

    paths = summary["paths"]
    for p in paths.values():
        assert Path(p).exists()

    payload = json.loads(Path(paths["batch_summary_json"]).read_text(encoding="utf-8"))
    assert payload["n_cases_run"] == 1
