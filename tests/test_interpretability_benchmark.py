from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from scripts.interpretability_benchmark import (
    active_recovery_metrics,
    direction_fidelity_metrics,
    dose_response_fidelity_metrics,
    importance_fidelity_metrics,
    interaction_recovery_metrics,
    metric_rows,
    summarize_rows,
    uncertainty_calibration_metrics,
    write_outputs,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_active_recovery_reports_perfect_and_false_discovery_cases() -> None:
    perfect = active_recovery_metrics(
        true_active=[0, 2],
        importance=[0.9, 0.1, 0.8, 0.0],
        selected=[0, 2],
        p=4,
    )

    assert perfect["f1"] == 1.0
    assert perfect["auroc_selection"] == 1.0
    assert perfect["auprc_selection"] == 1.0
    assert perfect["top_k_precision"] == 1.0

    partial = active_recovery_metrics(
        true_active=[0, 2],
        importance=[0.9, 0.7, 0.2, 0.0],
        selected=[0, 1],
        p=4,
    )

    assert partial["precision"] == 0.5
    assert partial["recall"] == 0.5
    assert partial["fdr"] == 0.5


def test_importance_and_direction_fidelity_use_known_truth() -> None:
    truth = np.array([1.0, 0.0, 0.5, 0.0])
    estimate = np.array([0.8, 0.1, 0.4, 0.0])
    rank = importance_fidelity_metrics(truth, estimate)

    assert rank["spearman"] > 0.8
    assert rank["kendall"] > 0.8
    assert rank["top_k_overlap"] == 1.0

    direction = direction_fidelity_metrics(
        true_signed=[1.0, 0.0, -0.5, 0.0],
        estimated_signed=[0.3, 0.2, 0.1, -0.1],
        active_idx=[0, 2],
    )

    assert direction["n_directional"] == 2.0
    assert direction["sign_accuracy"] == 0.5


def test_interaction_recovery_includes_auprc_and_signed_accuracy() -> None:
    pair_scores = {
        (0, 1): 0.9,
        (0, 2): 0.1,
        (1, 2): 0.2,
        (2, 3): 0.8,
    }
    metrics = interaction_recovery_metrics(
        true_pairs=[(0, 1), (2, 3)],
        pair_scores=pair_scores,
        true_signs={(0, 1): 1.0, (2, 3): -1.0},
        estimated_signs={(0, 1): 0.5, (2, 3): -0.2},
    )

    assert metrics["auroc"] == 1.0
    assert metrics["auprc"] == 1.0
    assert metrics["top_k_precision"] == 1.0
    assert metrics["interaction_sign_accuracy"] == 1.0


def test_dose_response_and_uncertainty_calibration_metrics_are_deterministic() -> None:
    grid = np.array([0.0, 1.0, 2.0])
    true_curve = np.array([0.0, 1.0, 2.0])
    estimated_curve = np.array([0.0, 1.2, 2.1])
    dose = dose_response_fidelity_metrics(
        grid,
        true_curve,
        grid,
        estimated_curve,
        expected_monotonic="increasing",
    )

    assert dose["curve_rmse"] > 0.0
    assert dose["curve_pearson"] > 0.99
    assert dose["monotonicity_violations"] == 0.0

    calibration = uncertainty_calibration_metrics(
        y_true=[0.0, 1.0, 2.0],
        lo=[-0.1, 0.9, 2.5],
        hi=[0.2, 1.1, 3.0],
        pvalues=[0.01, 0.20, 0.03, 0.80],
        true_active=[0],
        p=4,
        alpha=0.05,
    )

    assert calibration["coverage"] == 2 / 3
    assert calibration["n_rejected"] == 2.0
    assert calibration["empirical_fdr"] == 0.5
    assert calibration["null_fpr"] == 1 / 3


def test_summary_and_report_outputs_are_written(tmp_path: Path) -> None:
    rows = []
    rows.extend(metric_rows("deepmix_icl", "synthetic/easy", 0, "active_recovery", {"f1": 0.8}, "unit"))
    rows.extend(metric_rows("deepmix_icl", "synthetic/easy", 1, "active_recovery", {"f1": 1.0}, "unit"))
    rows.extend(metric_rows("plain_tabpfn", "synthetic/easy", 0, "active_recovery", {"f1": 0.4}, "unit"))

    summary = summarize_rows(rows)
    deepmix = [s for s in summary if s["method"] == "deepmix_icl" and s["metric"] == "f1"][0]
    assert deepmix["mean"] == 0.9
    assert deepmix["n"] == 2

    paths = write_outputs(rows, tmp_path)
    assert json.loads(paths["rows"].read_text())[0]["method"] == "deepmix_icl"
    assert "Interpretability Benchmark" in paths["report"].read_text()


def test_cli_synthetic_demo_smoke(tmp_path: Path) -> None:
    out = tmp_path / "ib"
    subprocess.run(
        [
            sys.executable,
            "scripts/interpretability_benchmark.py",
            "--synthetic-demo",
            "--seeds",
            "0",
            "--scenarios",
            "easy",
            "--out",
            str(out),
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    rows = json.loads((out / "interpretability_rows.json").read_text())
    summary = json.loads((out / "interpretability_summary.json").read_text())
    assert rows
    assert summary
    assert (out / "INTERPRETABILITY_BENCHMARK.md").exists()


def test_sota_wrapper_cli_synthetic_demo_smoke(tmp_path: Path) -> None:
    out = tmp_path / "sota"
    subprocess.run(
        [
            sys.executable,
            "scripts/run_interpretability_sota.py",
            "--full-bench",
            str(tmp_path / "missing_full_bench"),
            "--truth-recovery",
            str(tmp_path / "missing_truth"),
            "--interaction-recovery",
            str(tmp_path / "missing_interactions"),
            "--seeds",
            "0",
            "--scenarios",
            "easy",
            "--out",
            str(out),
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads((out / "interpretability_rows.json").read_text())
    assert (out / "INTERPRETABILITY_BENCHMARK.source").exists()
