from __future__ import annotations

from pathlib import Path

from deepmix.eval.full_benchmark_profile import run_full_benchmark_profile


def test_run_full_benchmark_profile_minimal(tmp_path: Path):
    out_dir = tmp_path / "full_profile"
    summary = run_full_benchmark_profile(
        out_dir=out_dir,
        run_unified_sim=False,
        run_type1=False,
        run_scalability=False,
        run_nhanes_core=False,
        niehs_cases_json=None,
    )
    assert str(summary["out_dir"]).endswith("full_profile")
    assert summary["sections"]["unified_simulation"]["enabled"] is False
    assert summary["sections"]["type1_error"]["enabled"] is False
    assert summary["sections"]["scalability"]["enabled"] is False
    assert summary["sections"]["nhanes_core_batch"]["enabled"] is False
    assert summary["sections"]["niehs_cases"]["enabled"] is False
    assert "summary_json" in summary["paths"]
    assert Path(summary["paths"]["summary_json"]).exists()
