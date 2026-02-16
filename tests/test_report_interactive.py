"""Unit tests for interactive report generation."""
from __future__ import annotations

from pathlib import Path

from deepmix.report.interactive import (
    build_interactive_report_html,
    summarize_for_beginner,
    write_interactive_report,
    write_interactive_report_from_json,
)


def _sample_report() -> dict:
    return {
        "metrics": {
            "deepmix": {"mse_test": 0.81, "train_time_sec": 12.3},
            "qgcomp": {"mse_test": 0.92, "train_time_sec": 0.1},
            "wqs": {"mse_test": 0.93, "train_time_sec": 0.2},
            "ols": {"mse_test": 0.95, "train_time_sec": 0.01},
        },
        "weights": {
            "rows": [
                {
                    "exposure": "EXPO_A",
                    "deepmix_shap_absnorm": 0.44,
                    "deepmix_absnorm": 0.40,
                    "deepmix_grad_mean": 0.23,
                    "qgcomp_beta": 0.15,
                    "wqs_weight": 0.38,
                },
                {
                    "exposure": "EXPO_B",
                    "deepmix_shap_absnorm": 0.22,
                    "deepmix_absnorm": 0.25,
                    "deepmix_grad_mean": -0.08,
                    "qgcomp_beta": -0.05,
                    "wqs_weight": 0.20,
                },
            ]
        },
        "interactions": {
            "top_attention_pairs": [
                {"pair": ["EXPO_A", "EXPO_B"], "weight": 0.32, "share_pct": 48.0},
                {"pair": ["EXPO_A", "EXPO_C"], "weight": -0.21, "share_pct": 24.0},
            ]
        },
        "dose_response": {
            "enabled": True,
            "curves": [
                {
                    "exposure": "EXPO_A",
                    "x_grid": [0.0, 1.0, 2.0],
                    "yhat_grid": [10.0, 11.5, 13.0],
                    "yhat_centered": [-1.0, 0.5, 2.0],
                }
            ],
        },
        "mixture": {
            "deepmix_psi_grad_sum": 1.73,
            "deepmix_psi_delta1": 0.42,
        },
        "causal_shift": {
            "type": "one_step_dr_shift",
            "dr_effect": 0.35,
            "dr_effect_ci95": [-0.1, 0.8],
        },
        "fairness": {"enabled": False},
    }


def test_summarize_for_beginner_basic():
    s = summarize_for_beginner(_sample_report())
    assert s["best_baseline_name"] == "qgcomp"
    assert s["deepmix_mse"] < s["best_baseline_mse"]
    assert s["top_exposure"] is not None
    assert s["top_exposure"]["exposure"] == "EXPO_A"
    assert s["top_pair"] is not None


def test_build_interactive_report_html_contains_sections():
    html = build_interactive_report_html(report=_sample_report(), title="Demo Report")
    assert "Demo Report" in html
    assert "Performance Comparison" in html
    assert "Top Exposure Table" in html
    assert "Dose-Response Explorer" in html
    assert "Fairness Snapshot" in html
    assert "plotly" in html.lower()


def test_write_interactive_report_outputs_file(tmp_path: Path):
    out = tmp_path / "report.html"
    path = write_interactive_report(report=_sample_report(), out_path=out, title="T")
    assert path.exists()
    txt = path.read_text(encoding="utf-8")
    assert "<html" in txt.lower()
    assert "DeepMix" in txt


def test_write_interactive_report_from_json(tmp_path: Path):
    src = tmp_path / "report.json"
    src.write_text(__import__("json").dumps(_sample_report()), encoding="utf-8")
    out = tmp_path / "report_from_json.html"
    path = write_interactive_report_from_json(report_path=src, out_path=out, title="From JSON")
    assert path.exists()
    txt = path.read_text(encoding="utf-8")
    assert "From JSON" in txt
