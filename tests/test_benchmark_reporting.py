from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path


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
