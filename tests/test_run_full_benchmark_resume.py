from __future__ import annotations

import json

from scripts.run_full_benchmark import (
    deduplicate_rows,
    load_existing_rows,
    result_key,
    write_results_atomic,
)


def _row(dataset: str, seed: int, method: str, rmse: float) -> dict:
    return {
        "suite": "nhanes_like",
        "dataset": dataset,
        "seed": seed,
        "name": method,
        "prediction": {"rmse": rmse},
        "selection": {},
        "compute": {},
    }


def test_result_key_identifies_benchmark_cell():
    row = _row("easy", 2, "deepmix_icl", 1.2)

    assert result_key(row) == ("nhanes_like", "easy", 2, "deepmix_icl")


def test_deduplicate_rows_keeps_first_completed_cell():
    rows = [
        _row("easy", 0, "tabpfn", 1.0),
        _row("easy", 0, "tabpfn", 9.0),
        _row("easy", 0, "deepmix_icl", 1.1),
    ]

    deduped = deduplicate_rows(rows)

    assert [row["prediction"]["rmse"] for row in deduped] == [1.0, 1.1]


def test_atomic_results_roundtrip_and_resume_deduplication(tmp_path):
    path = tmp_path / "results.json"
    rows = [
        _row("easy", 0, "tabpfn", 1.0),
        _row("easy", 0, "tabpfn", 9.0),
        _row("easy", 0, "deepmix_icl", 1.1),
    ]

    write_results_atomic(path, rows)

    assert json.loads(path.read_text()) == rows
    assert load_existing_rows(path) == [rows[0], rows[2]]
