"""Unit tests for NHANES stage26 summary utilities."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from deepmix.eval.nhanes_summary import (
    summarize_stage26_missing_sweep,
    summarize_stage26_run,
    write_stage26_missing_sweep_outputs,
    write_stage26_summary_outputs,
)


def _make_fake_run(tmp_path: Path) -> Path:
    run = tmp_path / "20260216_fake_run"
    run.mkdir(parents=True, exist_ok=True)

    metrics = pd.DataFrame(
        [
            {
                "scenario": "recent_JI",
                "panel": "PBCD",
                "outcome": "ghb",
                "seed": 0,
                "model": "deepmix",
                "mse_external": 0.90,
                "n_train": 3000,
                "n_test": 2800,
                "p_exposures": 5,
            },
            {
                "scenario": "recent_JI",
                "panel": "PBCD",
                "outcome": "ghb",
                "seed": 0,
                "model": "qgcomp",
                "mse_external": 0.95,
                "n_train": 3000,
                "n_test": 2800,
                "p_exposures": 5,
            },
            {
                "scenario": "recent_JI",
                "panel": "PBCD",
                "outcome": "ghb",
                "seed": 0,
                "model": "wqs",
                "mse_external": 0.99,
                "n_train": 3000,
                "n_test": 2800,
                "p_exposures": 5,
            },
        ]
    )
    metrics.to_csv(run / "external_seed_metrics.csv", index=False)

    meta = pd.DataFrame(
        [
            {
                "scenario": "recent_JI",
                "panel": "PBCD",
                "outcome": "ghb",
                "n_exposures": 5,
                "complete_n_train": 3000,
                "complete_n_test": 2800,
            }
        ]
    )
    meta.to_csv(run / "panel_metadata.csv", index=False)
    return run


def test_summarize_stage26_run_basic(tmp_path: Path):
    run = _make_fake_run(tmp_path)
    summary = summarize_stage26_run(run_dir=run, base_dir=tmp_path)
    assert summary["n_case_rows"] == 3
    assert summary["n_models"] == 3
    assert summary["n_scenarios"] == 1
    assert summary["n_panels"] == 1
    assert summary["n_outcomes"] == 1
    assert summary["deepmix_win_rate_vs_best_baseline"] == 1.0
    assert len(summary["model_performance"]) == 3


def test_write_stage26_summary_outputs(tmp_path: Path):
    run = _make_fake_run(tmp_path)
    summary = summarize_stage26_run(run_dir=run, base_dir=tmp_path)
    outputs = write_stage26_summary_outputs(summary=summary, out_dir=tmp_path / "out")
    for v in outputs.values():
        assert Path(v).exists()


def test_summarize_stage26_missing_sweep(tmp_path: Path):
    run_cc = _make_fake_run(tmp_path / "cc")
    df_cc = pd.read_csv(run_cc / "external_seed_metrics.csv")
    df_cc["missing_strategy"] = "complete_case"
    df_cc.to_csv(run_cc / "external_seed_metrics.csv", index=False)

    run_mi = _make_fake_run(tmp_path / "mi")
    df_mi = pd.read_csv(run_mi / "external_seed_metrics.csv")
    df_mi.loc[df_mi["model"] == "deepmix", "mse_external"] = 1.20
    df_mi["missing_strategy"] = "median_impute"
    df_mi.to_csv(run_mi / "external_seed_metrics.csv", index=False)

    summary = summarize_stage26_missing_sweep(run_dirs=[run_cc, run_mi], base_dir=tmp_path)
    assert summary["n_runs"] == 2
    strategies = {row["missing_strategy"] for row in summary["runs"]}
    assert "complete_case" in strategies
    assert "median_impute" in strategies
    assert isinstance(summary["strategy_run_summary"], list)
    assert "top_gain_cases" in summary
    assert "top_loss_cases" in summary

    outputs = write_stage26_missing_sweep_outputs(summary=summary, out_dir=tmp_path / "sweep_out")
    for v in outputs.values():
        assert Path(v).exists()
