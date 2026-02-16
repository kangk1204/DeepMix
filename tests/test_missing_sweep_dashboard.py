"""Tests for missing-sweep dashboard HTML generation."""
from __future__ import annotations

from pathlib import Path

from deepmix.report.missing_sweep_dashboard import build_missing_sweep_dashboard_html, write_missing_sweep_dashboard


def _fake_summary() -> dict:
    return {
        "n_runs": 2,
        "runs": [
            {
                "run_dir": "reports/r1",
                "missing_strategy": "complete_case",
                "delta_mean_mse_vs_best_baseline": -0.01,
                "test_sample_gain_pct_mean": 0.0,
            },
            {
                "run_dir": "reports/r2",
                "missing_strategy": "median_impute",
                "delta_mean_mse_vs_best_baseline": 0.02,
                "test_sample_gain_pct_mean": 8.0,
            },
        ],
        "strategy_case_summary": [
            {
                "missing_strategy": "complete_case",
                "deepmix_win_rate": 0.25,
                "delta_mse_mean": -0.01,
            },
            {
                "missing_strategy": "median_impute",
                "deepmix_win_rate": 0.55,
                "delta_mse_mean": 0.02,
            },
        ],
        "strategy_run_summary": [
            {
                "missing_strategy": "complete_case",
                "n_runs": 1,
                "deepmix_win_rate_run_mean": 0.25,
                "delta_mean_mse_run_mean": -0.01,
                "train_sample_gain_pct_mean": 0.0,
                "test_sample_gain_pct_mean": 0.0,
                "deepmix_rank_mean": 4.0,
                "deepmix_top1_rate_mean": 0.1,
            },
            {
                "missing_strategy": "median_impute",
                "n_runs": 1,
                "deepmix_win_rate_run_mean": 0.55,
                "delta_mean_mse_run_mean": 0.02,
                "train_sample_gain_pct_mean": 7.0,
                "test_sample_gain_pct_mean": 8.0,
                "deepmix_rank_mean": 2.0,
                "deepmix_top1_rate_mean": 0.5,
            },
        ],
        "strategy_model_performance": [
            {"missing_strategy": "complete_case", "model": "deepmix", "mean": 1.0},
            {"missing_strategy": "complete_case", "model": "qgcomp", "mean": 0.9},
            {"missing_strategy": "median_impute", "model": "deepmix", "mean": 0.8},
            {"missing_strategy": "median_impute", "model": "qgcomp", "mean": 0.9},
        ],
        "top_gain_cases": [
            {
                "missing_strategy": "median_impute",
                "scenario": "recent_JI",
                "panel": "PBCD",
                "outcome": "ghb",
                "delta_mse": 0.08,
                "improvement_pct": 7.2,
                "best_baseline_model": "qgcomp",
            }
        ],
        "top_loss_cases": [
            {
                "missing_strategy": "complete_case",
                "scenario": "recent_JI",
                "panel": "PFAS",
                "outcome": "tchol",
                "delta_mse": -0.05,
                "improvement_pct": -3.1,
                "best_baseline_model": "anchor_da",
            }
        ],
    }


def test_build_missing_sweep_dashboard_html_contains_title():
    html = build_missing_sweep_dashboard_html(summary=_fake_summary(), title="My Missing Dashboard")
    assert "My Missing Dashboard" in html
    assert "Figure 1. Strategy-Level Win-Rate and Delta MSE" in html
    assert "Plotly.newPlot" in html


def test_write_missing_sweep_dashboard(tmp_path: Path):
    out = write_missing_sweep_dashboard(
        summary=_fake_summary(),
        out_path=tmp_path / "missing_dashboard.html",
        title="Dashboard",
    )
    assert out.exists()
    txt = out.read_text(encoding="utf-8")
    assert "Dashboard" in txt
