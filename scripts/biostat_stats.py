"""
Biostatistics-grade re-analysis of the benchmark.

Addresses the following concerns a senior biostatistics reviewer would flag:

  1. Heterogeneous outcome scales — replace raw ΔRMSE with relative improvement
     (% RMSE reduction) per dataset, and a rank-based summary across datasets.
  2. Post-hoc after Friedman — Nemenyi pairwise comparison with Type I error
     control (instead of 28 separate Wilcoxons with Bonferroni).
  3. Bootstrap 95% CI on mean rank for each method (1000 resamples by dataset).
  4. Selection F1 variance — Levene's test for BKMR vs DeepMix-ICL variance
     difference on NHANES-like scenarios.
  5. Per-dataset paired inference using 3 seeds (Cohen's d_z, t-test) so the
     reader can see where the benefit is real vs noise.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


def load_rows(path: Path) -> list[dict]:
    return json.loads((path / "results.json").read_text())


def per_method_rmse_matrix(rows: list[dict]) -> tuple[list[str], list[tuple[str, str]], np.ndarray]:
    """Return (methods, dataset_keys, matrix[method, dataset]) with MEAN RMSE across seeds."""
    per: dict[str, dict[tuple[str, str], list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per[r["name"]][(r["suite"], r["dataset"])].append(float(r["prediction"]["rmse"]))
    methods = sorted(per)
    datasets = sorted({k for m in per.values() for k in m})
    M = np.zeros((len(methods), len(datasets)))
    for i, m in enumerate(methods):
        for j, k in enumerate(datasets):
            vals = per[m].get(k, [])
            M[i, j] = np.mean(vals) if vals else np.nan
    return methods, datasets, M


def relative_improvement(rmse_ref: np.ndarray, rmse_other: np.ndarray) -> np.ndarray:
    """(rmse_other - rmse_ref) / rmse_other → positive when ref is better, scale-invariant."""
    return (rmse_other - rmse_ref) / np.abs(rmse_other + 1e-12)


def nemenyi_critical_difference(n_methods: int, n_datasets: int, alpha: float = 0.05) -> float:
    """
    Nemenyi critical difference for pairwise rank comparison after Friedman.
    q_alpha from studentized range / sqrt(2) (Demsar 2006). Here we use a
    tabulated approximation for α=0.05 common in ML/biostat comparison.
    """
    # q_0.05 values for k methods (from Demsar 2006, Table 5):
    q_values = {
        2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
        9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354,
        15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544,
        21: 3.569, 22: 3.593, 23: 3.616, 24: 3.637, 25: 3.658, 26: 3.678,
        27: 3.696, 28: 3.714, 29: 3.732, 30: 3.749,
    }
    q = q_values.get(n_methods, q_values[min(30, max(2, n_methods))])
    return float(q * np.sqrt(n_methods * (n_methods + 1) / (6.0 * n_datasets)))


def bootstrap_mean_rank_ci(
    rows: list[dict],
    method: str,
    n_bootstrap: int = 1000,
    seed: int = 0,
    eligible_methods: set[str] | None = None,
) -> tuple[float, float, float]:
    """Return (mean_rank, ci_low, ci_high) by resampling datasets."""
    # Per (suite, dataset, seed): rank of `method` among all methods
    by_task: dict[tuple[str, str, int], list[tuple[str, float]]] = defaultdict(list)
    for r in rows:
        if eligible_methods is not None and r["name"] not in eligible_methods:
            continue
        by_task[(r["suite"], r["dataset"], int(r["seed"]))].append(
            (r["name"], float(r["prediction"]["rmse"]))
        )
    ranks: list[tuple[tuple[str, str], int]] = []
    for k, vs in by_task.items():
        vs.sort(key=lambda x: x[1])
        for rank, (m, _) in enumerate(vs, start=1):
            if m == method:
                ranks.append(((k[0], k[1]), rank))
                break
    if not ranks:
        return float("nan"), float("nan"), float("nan")

    # Cluster bootstrap by (suite, dataset) to respect pseudoreplication
    # structure (3 seeds per dataset are not independent).
    dataset_ranks: dict[tuple[str, str], list[int]] = defaultdict(list)
    for ds, rk in ranks:
        dataset_ranks[ds].append(rk)
    ds_list = list(dataset_ranks.keys())
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_bootstrap):
        sample_ds = rng.choice(len(ds_list), size=len(ds_list), replace=True)
        vals: list[int] = []
        for idx in sample_ds:
            vals.extend(dataset_ranks[ds_list[idx]])
        boot.append(np.mean(vals))
    boot = np.array(boot)
    return float(np.mean([r for _, r in ranks])), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def complete_method_case_matrix(
    methods: list[str],
    datasets: list[tuple[str, str]],
    matrix: np.ndarray,
    *,
    reference: str,
) -> tuple[list[str], np.ndarray, dict[str, list[str]]]:
    """Drop methods with missing dataset means before Friedman/Nemenyi ranks.

    Nemenyi compares average ranks on a common block design. If a method has
    missing dataset cells, ranking it via NaN placement can inflate or deflate
    comparisons. The conservative policy here keeps all datasets and removes
    methods that are incomplete across dataset-level means.
    """
    excluded: dict[str, list[str]] = {}
    keep_indices: list[int] = []
    for i, method in enumerate(methods):
        missing = [
            f"{suite}/{dataset}"
            for j, (suite, dataset) in enumerate(datasets)
            if not np.isfinite(matrix[i, j])
        ]
        if missing:
            excluded[method] = missing
        else:
            keep_indices.append(i)

    kept_methods = [methods[i] for i in keep_indices]
    if reference not in kept_methods:
        raise ValueError(
            f"reference {reference!r} has missing dataset cells and cannot be used "
            "for complete-case Nemenyi analysis"
        )
    if len(kept_methods) < 2:
        raise ValueError("need at least two complete methods for Nemenyi analysis")
    return kept_methods, matrix[keep_indices, :], excluded


def per_dataset_paired_inference(
    rows: list[dict], reference: str = "deepmix_icl"
) -> list[dict[str, Any]]:
    """For each dataset, paired t-test (3 seeds) between reference and every other method.

    Returns per-(dataset, method) rows with Cohen's d_z (paired effect size).
    """
    # Organize: method -> dataset -> {seed: rmse}
    per: dict[str, dict[tuple[str, str], dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        per[r["name"]][(r["suite"], r["dataset"])][int(r["seed"])] = float(r["prediction"]["rmse"])
    ref = per[reference]
    out = []
    for method, by_ds in per.items():
        if method == reference:
            continue
        for ds, seeds in by_ds.items():
            if ds not in ref:
                continue
            common_seeds = sorted(set(seeds) & set(ref[ds]))
            if len(common_seeds) < 2:
                continue
            r_vals = np.array([ref[ds][s] for s in common_seeds])
            o_vals = np.array([seeds[s] for s in common_seeds])
            diff = r_vals - o_vals  # neg = ref better
            mean_diff = diff.mean()
            sd_diff = diff.std(ddof=1) if len(diff) > 1 else 0.0
            if sd_diff < 1e-12:
                d_z = 0.0 if abs(mean_diff) < 1e-12 else (
                    float("inf") * np.sign(mean_diff)
                )
                p_val = float("nan")
            else:
                d_z = mean_diff / sd_diff  # paired Cohen's d_z
                t_stat = mean_diff / (sd_diff / np.sqrt(len(diff)))
                # one-sided: ref better (mean_diff < 0)
                p_val = float(stats.t.sf(-t_stat, df=len(diff) - 1))
            rel_impr = (o_vals.mean() - r_vals.mean()) / (abs(o_vals.mean()) + 1e-12)
            out.append({
                "dataset": f"{ds[0]}/{ds[1]}",
                "method": method,
                "n_seeds": len(common_seeds),
                "mean_delta_rmse": float(mean_diff),
                "relative_improvement_pct": float(rel_impr * 100),
                "cohen_dz": float(d_z),
                "p_ref_better": float(p_val),
            })
    return out


def selection_variance_test(rows: list[dict]) -> dict[str, Any]:
    """Levene's test: is DeepMix-ICL selection F1 variance different from BKMR's?"""
    sel_by_method: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r["suite"] != "nhanes_like":
            continue
        f1 = r["selection"].get("f1", float("nan"))
        if np.isfinite(f1):
            sel_by_method[r["name"]].append(float(f1))
    out: dict[str, Any] = {}
    if "deepmix_icl" in sel_by_method and "bkmr" in sel_by_method:
        icl = np.asarray(sel_by_method["deepmix_icl"])
        bkmr = np.asarray(sel_by_method["bkmr"])
        if len(icl) >= 3 and len(bkmr) >= 3:
            # Levene's test (median-centered; Brown-Forsythe — robust)
            W, p_lev = stats.levene(icl, bkmr, center="median")
            out["levene_icl_vs_bkmr"] = {
                "W": float(W),
                "p_value": float(p_lev),
                "icl_std": float(np.std(icl, ddof=1)),
                "bkmr_std": float(np.std(bkmr, ddof=1)),
                "ratio": float(np.std(bkmr, ddof=1) / max(np.std(icl, ddof=1), 1e-9)),
                "n_icl": int(len(icl)),
                "n_bkmr": int(len(bkmr)),
                "interpretation": (
                    "Reject H0: variances differ" if p_lev < 0.05
                    else "Cannot reject H0: no variance difference detected"
                ),
            }
    return out


def coverage_ci(n_covered: int, n_total: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Wilson 95% CI for coverage proportion."""
    p_hat = n_covered / n_total
    z = stats.norm.ppf(1 - alpha / 2)
    denom = 1 + z * z / n_total
    center = (p_hat + z * z / (2 * n_total)) / denom
    margin = z * np.sqrt(p_hat * (1 - p_hat) / n_total + z * z / (4 * n_total * n_total)) / denom
    return float(p_hat), float(max(0, center - margin)), float(min(1, center + margin))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results/full_bench_v9")
    ap.add_argument("--reference", default="deepmix_icl")
    args = ap.parse_args()

    inp = Path(args.inp)
    rows = load_rows(inp)
    print(f"Loaded {len(rows)} evaluations")

    all_methods, datasets, M_all = per_method_rmse_matrix(rows)
    print(f"Methods: {len(all_methods)}, Datasets: {len(datasets)}")
    methods, M, excluded = complete_method_case_matrix(
        all_methods,
        datasets,
        M_all,
        reference=args.reference,
    )
    if excluded:
        print(
            "Complete-case Nemenyi excludes methods with missing dataset cells: "
            + ", ".join(sorted(excluded))
        )
    print(f"Complete-case methods for Nemenyi: {len(methods)}")

    # --- 1. Nemenyi post-hoc CD ---
    n_methods = len(methods)
    n_datasets = len(datasets)
    # Compute mean ranks across datasets
    ranks = np.vstack([
        stats.rankdata(M[:, j], method="average")
        for j in range(M.shape[1])
    ]).T
    mean_ranks = ranks.mean(axis=1)
    order = np.argsort(mean_ranks)
    cd = nemenyi_critical_difference(n_methods, n_datasets, alpha=0.05)

    print(f"\n=== Nemenyi post-hoc (α=0.05, k={n_methods}, N={n_datasets}) ===")
    print(f"Critical difference: {cd:.3f}")
    print(f"Two methods differ significantly iff |ΔmeanRank| > {cd:.3f}\n")
    print(f"{'#':>3} {'Method':<22} {'Mean rank':>10} {'Δ vs best':>10} {'Sig vs best':>12}")
    best_rank = mean_ranks[order[0]]
    for pos, idx in enumerate(order, start=1):
        mr = mean_ranks[idx]
        delta = mr - best_rank
        sig = "—" if pos == 1 else ("*" if delta > cd else "ns")
        print(f"{pos:>3} {methods[idx]:<22} {mr:>10.2f} {delta:>10.2f} {sig:>12}")

    # --- 2. Bootstrap CI on mean rank for top-10 methods ---
    print(f"\n=== Bootstrap 95% CI on mean rank (cluster-bootstrap by dataset) ===")
    for idx in order[:10]:
        m = methods[idx]
        mr, lo, hi = bootstrap_mean_rank_ci(
            rows,
            m,
            n_bootstrap=1000,
            seed=0,
            eligible_methods=set(methods),
        )
        print(f"  {m:<22} mean_rank = {mr:.2f} (95% CI [{lo:.2f}, {hi:.2f}])")

    # --- 3. Per-dataset paired inference with Cohen's d_z ---
    per_ds = per_dataset_paired_inference(rows, reference=args.reference)
    # Show only significant (Cohen's d_z > 0.5 indicates moderate effect)
    # and for env-tox methods
    envtox = {"bkmr", "wqs", "qgcomp", "ers", "gam", "group_lasso",
              "sparse_group_lasso", "adaptive_lasso"}
    print(f"\n=== Per-dataset paired inference (deepmix_icl vs env-tox methods) ===")
    print(f"{'Dataset':<34} {'Method':<16} {'Δ RMSE%':>10} {'d_z':>8} {'p':>10}")
    for r in sorted(per_ds, key=lambda x: (x["method"], x["dataset"])):
        if r["method"] not in envtox:
            continue
        rel = r["relative_improvement_pct"]
        dz = r["cohen_dz"]
        p = r["p_ref_better"]
        marker = " 🏆" if rel > 0 and dz > 0.8 else (" ⚠️" if rel < 0 else "")
        print(f"  {r['dataset']:<32} {r['method']:<16} {rel:>+9.1f}% {dz:>+8.2f} {p:>10.4f}{marker}")

    # --- 4. Selection variance test ---
    sv = selection_variance_test(rows)
    print(f"\n=== Selection F1 variance test (NHANES-like suite) ===")
    if "levene_icl_vs_bkmr" in sv:
        v = sv["levene_icl_vs_bkmr"]
        print(f"  DeepMix-ICL F1 std = {v['icl_std']:.3f} (n={v['n_icl']})")
        print(f"  BKMR F1 std       = {v['bkmr_std']:.3f} (n={v['n_bkmr']})")
        print(f"  Ratio (BKMR/ICL)  = {v['ratio']:.2f}×")
        print(f"  Levene's test: W={v['W']:.3f}, p={v['p_value']:.4f}")
        print(f"  → {v['interpretation']}")

    # Save structured output
    out = {
        "nemenyi": {
            "critical_difference": cd,
            "n_methods": n_methods,
            "n_methods_input": len(all_methods),
            "n_datasets": n_datasets,
            "rank_policy": "complete_method_case_dataset_mean_rmse",
            "excluded_methods_missing_dataset_cells": excluded,
            "datasets": [f"{suite}/{dataset}" for suite, dataset in datasets],
            "mean_ranks": {m: float(mr) for m, mr in zip(methods, mean_ranks)},
        },
        "bootstrap_rank_ci": {
            methods[idx]: dict(
                zip(["mean_rank", "ci_low", "ci_high"],
                    bootstrap_mean_rank_ci(
                        rows,
                        methods[idx],
                        n_bootstrap=1000,
                        seed=0,
                        eligible_methods=set(methods),
                    ))
            )
            for idx in order[:10]
        },
        "per_dataset_paired": per_ds,
        "selection_variance": sv,
    }
    (inp / "biostat_stats.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved: {inp/'biostat_stats.json'}")


if __name__ == "__main__":
    main()
