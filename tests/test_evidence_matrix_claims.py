from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def _load_json(path: str):
    return json.loads((ROOT / path).read_text())


def _mean_by_method(rows: list[dict], field: str) -> dict[str, float]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        buckets[row["method"]].append(float(row[field]))
    return {method: mean(vals) for method, vals in buckets.items()}


def test_benchmark_artifacts_only_support_narrow_prediction_claims() -> None:
    paired = _load_json("results/full_bench_v9/paired_stats.json")
    biostat = _load_json("results/full_bench_v9/biostat_stats.json")

    mean_ranks = biostat["nemenyi"]["mean_ranks"]
    tabpfn_rank = mean_ranks["tabpfn"]
    deepmix_rank = mean_ranks["deepmix_icl"]
    cd = float(biostat["nemenyi"]["critical_difference"])

    assert biostat["nemenyi"]["n_datasets"] == 20
    # ``biostat_stats.py`` reports two counts: ``n_methods_input`` is the
    # benchmark's full method count, and ``n_methods`` is the complete-case
    # count actually used for Nemenyi ranks (R-bridge methods with missing
    # dataset cells are excluded by ``complete_method_case_matrix``).
    assert biostat["nemenyi"]["n_methods_input"] == 32
    assert biostat["nemenyi"]["n_methods"] == 29
    assert tabpfn_rank < deepmix_rank
    assert (deepmix_rank - tabpfn_rank) < cd

    tabpfn_vs_deepmix = next(
        row for row in paired["paired_wilcoxon_vs_reference"] if row["method"] == "tabpfn"
    )
    assert paired["reference"] == "deepmix_icl"
    assert tabpfn_vs_deepmix["mean_other_rmse"] < tabpfn_vs_deepmix["mean_ref_rmse"]
    assert tabpfn_vs_deepmix["p_two_sided"] < 0.05


def test_truth_recovery_supports_backend_integration_not_tabpfn_backend_superiority() -> None:
    rows = _load_json("results/truth_recovery/truth_recovery_psi.json")

    abs_bias = _mean_by_method(rows, "bias")
    abs_bias = {k: abs(v) for k, v in abs_bias.items()}
    coverage = {
        method: mean([bool(row["covered"]) for row in rows if row["method"] == method])
        for method in {row["method"] for row in rows}
    }

    assert abs_bias["bkmr_surrogate"] < abs_bias["deepmix_icl"]
    assert abs_bias["qgcomp"] < abs_bias["deepmix_icl"]
    assert coverage["bkmr_surrogate"] > coverage["deepmix_icl"]
    assert coverage["qgcomp"] > coverage["deepmix_icl"]


def test_interaction_recovery_does_not_show_clear_overlay_gain_over_plain_tabpfn() -> None:
    rows = _load_json("results/interaction_recovery/interaction_recovery.json")

    mean_auroc = _mean_by_method(rows, "auroc")

    assert mean_auroc["bkmr_surrogate"] > mean_auroc["deepmix_icl"]
    assert mean_auroc["random_forest"] > mean_auroc["deepmix_icl"]
    assert abs(mean_auroc["deepmix_icl"] - mean_auroc["plain_tabpfn"]) < 0.05


def test_semi_synthetic_nhanes_supports_close_prediction_but_not_bkmr_replacement() -> None:
    rows = _load_json("results/semi_synthetic_v2/results.json")

    mean_rmse = _mean_by_method(rows, "rmse")
    mean_abs_psi_bias = {
        method: mean([abs(float(row["psi_bias"])) for row in rows if row["method"] == method])
        for method in {row["method"] for row in rows}
    }
    coverage = {
        method: mean([bool(row["covered"]) for row in rows if row["method"] == method])
        for method in {row["method"] for row in rows}
    }

    assert abs(mean_rmse["deepmix_icl"] - mean_rmse["bkmr"]) <= 0.05
    assert mean_abs_psi_bias["deepmix_icl"] > mean_abs_psi_bias["bkmr"]
    assert coverage["deepmix_icl"] == 1.0
    assert coverage["bkmr"] == 1.0
