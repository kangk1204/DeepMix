"""CLI parser smoke tests for newly added user-facing commands."""
from __future__ import annotations

from deepmix._cli import _build_parser


def test_parse_doctor():
    p = _build_parser()
    ns = p.parse_args(["doctor"])
    assert ns.cmd == "doctor"


def test_parse_report_interactive():
    p = _build_parser()
    ns = p.parse_args(
        [
            "report",
            "interactive",
            "--input",
            "reports/demo.json",
            "--out",
            "reports/demo.html",
        ]
    )
    assert ns.cmd == "report"
    assert ns.report_cmd == "interactive"


def test_parse_fit_beginner():
    p = _build_parser()
    ns = p.parse_args(
        [
            "fit",
            "beginner",
            "--data",
            "data/demo.csv",
            "--outcome",
            "Y",
            "--exposures",
            "X1",
            "X2",
        ]
    )
    assert ns.cmd == "fit"
    assert ns.fit_cmd == "beginner"


def test_parse_fit_compare():
    p = _build_parser()
    ns = p.parse_args(
        [
            "fit",
            "compare",
            "--data",
            "data/demo.csv",
            "--outcome",
            "Y",
            "--exposures",
            "X1",
            "X2",
        ]
    )
    assert ns.cmd == "fit"
    assert ns.fit_cmd == "compare"
    assert ns.missing_strategy == "complete_case"


def test_parse_eval_nhanes_summary():
    p = _build_parser()
    ns = p.parse_args(
        [
            "eval",
            "nhanes-summary",
            "--base-dir",
            "reports/paper_eval/stage26_runs",
            "--out-dir",
            "reports/nhanes_generalization_summary",
        ]
    )
    assert ns.cmd == "eval"
    assert ns.eval_cmd == "nhanes-summary"


def test_parse_eval_nhanes_missing_sweep():
    p = _build_parser()
    ns = p.parse_args(
        [
            "eval",
            "nhanes-missing-sweep",
            "--base-dir",
            "reports/paper_eval/stage26_runs",
            "--out-dir",
            "reports/nhanes_missing_sweep_summary",
        ]
    )
    assert ns.cmd == "eval"
    assert ns.eval_cmd == "nhanes-missing-sweep"
    assert ns.dashboard_html is None
    assert "Missing-Data Strategy Dashboard" in ns.dashboard_title


def test_parse_eval_nhanes_core_compare_batch():
    p = _build_parser()
    ns = p.parse_args(
        [
            "eval",
            "nhanes-core-compare-batch",
            "--base-dir",
            "reports/paper_eval/stage26_runs",
            "--out-dir",
            "reports/nhanes_core_compare_batch",
            "--dataset-side",
            "external",
            "--missing-strategy",
            "median_impute",
            "--max-cases",
            "5",
        ]
    )
    assert ns.cmd == "eval"
    assert ns.eval_cmd == "nhanes-core-compare-batch"
    assert ns.dataset_side == "external"
    assert ns.missing_strategy == "median_impute"
    assert ns.max_cases == 5


def test_parse_fit_gaussian_new_flags():
    p = _build_parser()
    ns = p.parse_args(
        [
            "fit",
            "gaussian",
            "--data",
            "data/demo.csv",
            "--outcome",
            "Y",
            "--exposures",
            "X1",
            "X2",
            "--fit-preset",
            "hd_cpu",
            "--auto-hd",
            "--missing-strategy",
            "median_impute",
            "--importance-permutation",
            "--importance-permutation-repeats",
            "30",
            "--importance-alpha",
            "0.1",
            "--comparison-out-dir",
            "reports/core4",
        ]
    )
    assert ns.fit_preset == "hd_cpu"
    assert ns.auto_hd is True
    assert ns.missing_strategy == "median_impute"
    assert ns.importance_permutation is True
    assert str(ns.comparison_out_dir).endswith("reports/core4")
