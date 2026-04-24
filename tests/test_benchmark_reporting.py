from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from scripts.biostat_stats import complete_method_case_matrix, per_method_rmse_matrix
from scripts.generate_final_report import make_report


REPO_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_BENCH = REPO_ROOT / "results" / "full_bench_v9"
CANONICAL_REPORT = REPO_ROOT / "results" / "SOTA_REPORT_V9_FINAL.md"
REPORT_DATE = "2026-04-24"


def _run(*args: str) -> None:
    subprocess.run(
        [sys.executable, *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def test_reporting_pipeline_regenerates_canonical_v9_artifacts(tmp_path):
    bench_dir = tmp_path / "full_bench_v9"
    bench_dir.mkdir()
    shutil.copy2(CANONICAL_BENCH / "results.json", bench_dir / "results.json")

    _run("scripts/paired_stats.py", "--in", str(bench_dir))
    _run("scripts/biostat_stats.py", "--in", str(bench_dir))
    _run("scripts/publication_tables.py", "--in", str(bench_dir))

    report_out = tmp_path / "SOTA_REPORT_V9_FINAL.md"
    _run(
        "scripts/generate_final_report.py",
        "--in",
        str(bench_dir),
        "--out",
        str(report_out),
        "--date",
        REPORT_DATE,
        "--display-in",
        "results/full_bench_v9",
        "--display-out",
        "results/SOTA_REPORT_V9_FINAL.md",
        "--benchmark-epochs",
        "200",
    )

    assert json.loads((bench_dir / "paired_stats.json").read_text()) == json.loads(
        (CANONICAL_BENCH / "paired_stats.json").read_text()
    )
    assert json.loads((bench_dir / "biostat_stats.json").read_text()) == json.loads(
        (CANONICAL_BENCH / "biostat_stats.json").read_text()
    )

    for name in [
        "PUBLICATION_TABLE_1_ranking.md",
        "PUBLICATION_TABLE_1_ranking.tex",
        "PUBLICATION_TABLE_2_envtox.md",
        "PUBLICATION_TABLE_2_envtox.tex",
        "PUBLICATION_TABLE_3_per_dataset.md",
        "PUBLICATION_TABLE_3_per_dataset.tex",
    ]:
        assert (bench_dir / name).read_text() == (CANONICAL_BENCH / name).read_text()

    assert report_out.read_text() == CANONICAL_REPORT.read_text()


def test_biostat_nemenyi_uses_complete_method_case_matrix():
    rows = [
        {"suite": "s", "dataset": "d1", "seed": 0, "name": "deepmix_icl", "prediction": {"rmse": 1.0}},
        {"suite": "s", "dataset": "d1", "seed": 0, "name": "tabpfn", "prediction": {"rmse": 0.9}},
        {"suite": "s", "dataset": "d1", "seed": 0, "name": "r_bridge", "prediction": {"rmse": 1.2}},
        {"suite": "s", "dataset": "d2", "seed": 0, "name": "deepmix_icl", "prediction": {"rmse": 1.1}},
        {"suite": "s", "dataset": "d2", "seed": 0, "name": "tabpfn", "prediction": {"rmse": 1.0}},
    ]

    methods, datasets, matrix = per_method_rmse_matrix(rows)
    kept_methods, complete_matrix, excluded = complete_method_case_matrix(
        methods,
        datasets,
        matrix,
        reference="deepmix_icl",
    )

    assert kept_methods == ["deepmix_icl", "tabpfn"]
    assert complete_matrix.shape == (2, 2)
    assert excluded == {"r_bridge": ["s/d2"]}


def test_report_uses_input_label_and_conservative_tabpfn_language():
    rows = [
        {"suite": "s", "dataset": "d1", "seed": 0, "name": "deepmix_icl", "prediction": {"rmse": 1.1}, "selection": {}},
        {"suite": "s", "dataset": "d1", "seed": 0, "name": "tabpfn", "prediction": {"rmse": 1.0}, "selection": {}},
        {"suite": "s", "dataset": "d2", "seed": 0, "name": "deepmix_icl", "prediction": {"rmse": 1.2}, "selection": {}},
        {"suite": "s", "dataset": "d2", "seed": 0, "name": "tabpfn", "prediction": {"rmse": 1.1}, "selection": {}},
    ]
    stats = {
        "friedman": {},
        "paired_wilcoxon_vs_reference": [
            {
                "method": "tabpfn",
                "n_pairs": 2,
                "ref_wins": 0,
                "mean_delta": 0.1,
                "p_ref_better": 1.0,
                "p_two_sided": 0.01,
            }
        ],
    }
    biostat = {
        "nemenyi": {
            "critical_difference": 2.0,
            "n_datasets": 2,
            "mean_ranks": {"deepmix_icl": 2.0, "tabpfn": 1.0},
        }
    }

    report = make_report(
        rows,
        stats,
        biostat=biostat,
        input_dir="results/full_bench_v10_precision",
    )

    assert "# DeepMix-ICL: Benchmark Report Synchronized to `full_bench_v10_precision`" in report
    assert "small TabPFN edge" in report
    assert "statistically equivalent predictors" not in report
