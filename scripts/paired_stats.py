"""
Paired statistical analysis for DeepMix benchmark results.

Generates:
- Per-method RMSE mean ± std across seeds
- Paired Wilcoxon signed-rank tests: DeepMix-ICL vs each competitor
- Friedman test for overall significance across methods
- Per-dataset win counts with 95% binomial CI
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


def load_results(path: Path) -> list[dict]:
    return json.loads(path.read_text())


def per_dataset_rmse(rows: list[dict]) -> dict[str, dict[tuple[str, str, int], float]]:
    """method -> (suite, dataset, seed) -> RMSE"""
    out: dict[str, dict[tuple[str, str, int], float]] = defaultdict(dict)
    for r in rows:
        key = (r["suite"], r["dataset"], int(r["seed"]))
        out[r["name"]][key] = float(r["prediction"]["rmse"])
    return out


def paired_wilcoxon_vs_reference(
    per_method: dict[str, dict[tuple[str, str, int], float]],
    reference: str = "deepmix_icl",
) -> list[dict[str, Any]]:
    """Paired Wilcoxon signed-rank: ref vs every other method.

    H0: RMSE distributions equal.
    H_alt (one-sided): reference < other  (reference is better).
    """
    if reference not in per_method:
        raise KeyError(f"reference {reference!r} not in results")
    ref = per_method[reference]
    out = []
    for m, d in per_method.items():
        if m == reference:
            continue
        common = sorted(set(ref).intersection(d))
        if len(common) < 5:
            continue
        r = np.array([ref[k] for k in common])
        o = np.array([d[k] for k in common])
        diff = r - o
        n_ref_wins = int((diff < 0).sum())
        n_ties = int((diff == 0).sum())
        n = len(common)
        try:
            w_stat, p_two = stats.wilcoxon(r, o, zero_method="wilcox")
            p_less = stats.wilcoxon(r, o, zero_method="wilcox", alternative="less").pvalue
        except Exception as e:
            p_two = float("nan")
            p_less = float("nan")
        out.append(
            {
                "method": m,
                "n_pairs": n,
                "ref_wins": n_ref_wins,
                "ties": n_ties,
                "mean_ref_rmse": float(r.mean()),
                "mean_other_rmse": float(o.mean()),
                "mean_delta": float(diff.mean()),
                "median_delta": float(np.median(diff)),
                "p_two_sided": float(p_two),
                "p_ref_better": float(p_less),
            }
        )
    out.sort(key=lambda x: x["p_ref_better"])
    return out


def friedman_overall(per_method: dict[str, dict[tuple[str, str, int], float]]) -> dict[str, float]:
    """Friedman test across all (dataset, seed) combos comparing all methods."""
    # Build method × task matrix
    keys = sorted(set().union(*[set(d.keys()) for d in per_method.values()]))
    # Only keep tasks where all methods have a value
    full_keys = [k for k in keys if all(k in d for d in per_method.values())]
    if len(full_keys) < 5:
        return {"F": float("nan"), "p": float("nan"), "k_tasks": len(full_keys)}
    methods = sorted(per_method.keys())
    M = np.array([[per_method[m][k] for k in full_keys] for m in methods])  # (n_methods, n_tasks)
    # Friedman needs samples as columns of arrays: k groups
    F, p = stats.friedmanchisquare(*[M[i] for i in range(M.shape[0])])
    return {"F": float(F), "p": float(p), "k_tasks": len(full_keys), "n_methods": len(methods)}


def per_method_summary(per_method: dict[str, dict[tuple[str, str, int], float]]) -> list[dict[str, Any]]:
    out = []
    for m, d in per_method.items():
        vals = np.array(list(d.values()))
        out.append(
            {
                "method": m,
                "n_obs": len(vals),
                "rmse_mean": float(vals.mean()),
                "rmse_std": float(vals.std()),
                "rmse_median": float(np.median(vals)),
            }
        )
    out.sort(key=lambda x: x["rmse_mean"])
    return out


def rank_variance_per_method(
    per_method: dict[str, dict[tuple[str, str, int], float]],
) -> list[dict[str, Any]]:
    """
    For each method, compute per-dataset mean rank and std of rank across seeds.
    Rank is computed per (suite, dataset, seed) across all methods.
    """
    # Aggregate into matrix: method × (suite, dataset, seed)
    all_keys = sorted(set().union(*[set(d.keys()) for d in per_method.values()]))
    # Build per-task rankings
    ranks_per_method: dict[str, list[int]] = defaultdict(list)
    for k in all_keys:
        # Collect (method, rmse) for this task
        per_task = [(m, d[k]) for m, d in per_method.items() if k in d]
        if len(per_task) < 2:
            continue
        per_task.sort(key=lambda x: x[1])
        for rank, (m, _) in enumerate(per_task, start=1):
            ranks_per_method[m].append(rank)

    # For each method, group by dataset and compute within-dataset rank variance
    dataset_rank_std: dict[str, list[float]] = defaultdict(list)
    for m, d in per_method.items():
        by_dataset: dict[tuple[str, str], list[int]] = defaultdict(list)
        for k in d:
            task_per = [(mm, dd[k]) for mm, dd in per_method.items() if k in dd]
            task_per.sort(key=lambda x: x[1])
            for rank, (mm, _) in enumerate(task_per, start=1):
                if mm == m:
                    by_dataset[(k[0], k[1])].append(rank)
                    break
        # std within each dataset (across seeds)
        for ranks in by_dataset.values():
            if len(ranks) > 1:
                dataset_rank_std[m].append(float(np.std(ranks)))

    out = []
    for m, ranks in ranks_per_method.items():
        mean_rank = float(np.mean(ranks))
        rank_std = float(np.std(ranks))
        stds = dataset_rank_std.get(m, [])
        within_ds_std = float(np.mean(stds)) if stds else float("nan")
        out.append(
            {
                "method": m,
                "mean_rank": mean_rank,
                "overall_rank_std": rank_std,
                "within_dataset_rank_std": within_ds_std,
                "n_tasks": len(ranks),
            }
        )
    out.sort(key=lambda x: x["mean_rank"])
    return out


def per_dataset_seed_win_counts(
    per_method: dict[str, dict[tuple[str, str, int], float]],
) -> dict[str, dict[str, Any]]:
    """For each (dataset, seed), count which method has lowest RMSE.

    Returns per-method win counts across all (dataset, seed) tasks.
    """
    keys = sorted(set().union(*[set(d.keys()) for d in per_method.values()]))
    wins: dict[str, int] = defaultdict(int)
    n_tasks = len(keys)
    for k in keys:
        best_m, best_v = None, float("inf")
        for m, d in per_method.items():
            if k in d and d[k] < best_v:
                best_v = d[k]
                best_m = m
        if best_m is not None:
            wins[best_m] += 1

    # 95% binomial CI (Wilson)
    out: dict[str, dict[str, Any]] = {}
    for m, w in wins.items():
        # Wilson score interval for win rate
        n = n_tasks
        p_hat = w / n
        z = 1.96
        denom = 1 + z * z / n
        center = (p_hat + z * z / (2 * n)) / denom
        margin = z * np.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n)) / denom
        out[m] = {
            "wins": w,
            "n_tasks": n,
            "win_rate": float(p_hat),
            "ci_low": float(max(0, center - margin)),
            "ci_high": float(min(1, center + margin)),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", default="results/full_bench_v9")
    p.add_argument("--reference", default="deepmix_icl")
    p.add_argument("--alpha", type=float, default=0.05)
    args = p.parse_args()

    path = Path(args.inp)
    rows = load_results(path / "results.json")
    print(f"Loaded {len(rows)} rows from {path/'results.json'}")

    pm = per_dataset_rmse(rows)
    print(f"Methods: {len(pm)}")

    # Overall Friedman test
    fr = friedman_overall(pm)
    print(f"\nFriedman: F = {fr['F']:.2f}, p = {fr['p']:.3e}, k_tasks = {fr['k_tasks']}")

    # Per-method summary
    summ = per_method_summary(pm)
    print(f"\n=== Per-method RMSE summary ===")
    print(f"{'Method':<20} {'n':>4} {'mean':>10} {'std':>8} {'median':>10}")
    for s in summ:
        print(
            f"{s['method']:<20} {s['n_obs']:>4} {s['rmse_mean']:>10.3f} "
            f"{s['rmse_std']:>8.3f} {s['rmse_median']:>10.3f}"
        )

    # Rank variance analysis
    rank_var = rank_variance_per_method(pm)
    print(f"\n=== Rank variance per method (seed robustness) ===")
    print(f"{'Method':<20} {'mean_rank':>10} {'overall_std':>12} {'within_ds_std':>14}")
    for r in rank_var[:15]:
        print(
            f"{r['method']:<20} {r['mean_rank']:>10.2f} {r['overall_rank_std']:>12.3f} "
            f"{r['within_dataset_rank_std']:>14.3f}"
        )

    # Win counts with CI
    wins = per_dataset_seed_win_counts(pm)
    print(f"\n=== Win counts per (dataset, seed) ===")
    print(f"{'Method':<20} {'wins':>5} {'rate':>7} {'95% CI':>20}")
    for m, w in sorted(wins.items(), key=lambda kv: -kv[1]["wins"]):
        print(
            f"{m:<20} {w['wins']:>5} {w['win_rate']:>6.2%} "
            f"[{w['ci_low']:.2%}, {w['ci_high']:.2%}]"
        )

    # Paired Wilcoxon vs reference
    comp = paired_wilcoxon_vs_reference(pm, reference=args.reference)
    print(f"\n=== Paired Wilcoxon: {args.reference} vs each method ===")
    print(f"(p_ref_better: H_alt = '{args.reference}' has lower RMSE)")
    print(f"{'Method':<20} {'n':>4} {'ref_wins':>9} {'Δ_mean':>10} {'p_ref<':>9} {'sig?':>6}")
    for c in comp:
        sig = "***" if c["p_ref_better"] < 0.001 else (
            "**" if c["p_ref_better"] < 0.01 else (
                "*" if c["p_ref_better"] < args.alpha else "ns"
            )
        )
        print(
            f"{c['method']:<20} {c['n_pairs']:>4} {c['ref_wins']:>9} "
            f"{c['mean_delta']:>+10.4f} {c['p_ref_better']:>9.3e} {sig:>6}"
        )

    # Save JSON
    out = {
        "friedman": fr,
        "per_method_summary": summ,
        "rank_variance": rank_var,
        "paired_wilcoxon_vs_reference": comp,
        "win_counts": wins,
        "reference": args.reference,
        "alpha": args.alpha,
    }
    out_path = path / "paired_stats.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
