"""
Compare v6 (with standardization leakage) vs v7 (leakage-free).

Quantifies:
- Per-dataset mean RMSE change (v7 - v6)
- Per-method mean rank change
- Whether ranking is preserved (key robustness claim)
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_rows(path: Path) -> list[dict]:
    return json.loads((path / "results.json").read_text())


def per_method_rmse(rows: list[dict]) -> dict[str, dict[tuple[str, str, int], float]]:
    out: dict[str, dict[tuple[str, str, int], float]] = defaultdict(dict)
    for r in rows:
        k = (r["suite"], r["dataset"], int(r["seed"]))
        out[r["name"]][k] = float(r["prediction"]["rmse"])
    return out


def mean_rank(rows: list[dict]) -> dict[str, float]:
    by_task = defaultdict(list)
    for r in rows:
        by_task[(r["suite"], r["dataset"], int(r["seed"]))].append(
            (r["name"], r["prediction"]["rmse"])
        )
    ranks = defaultdict(list)
    for vs in by_task.values():
        vs.sort(key=lambda x: x[1])
        for rank, (m, _) in enumerate(vs, start=1):
            ranks[m].append(rank)
    return {m: float(np.mean(rs)) for m, rs in ranks.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v6", default="results/full_bench_merged")
    ap.add_argument("--v7", default="results/full_bench_v7")
    args = ap.parse_args()

    v6 = load_rows(Path(args.v6))
    v7 = load_rows(Path(args.v7))
    print(f"v6: {len(v6)} evaluations, v7: {len(v7)} evaluations")

    # Per-dataset shared-task RMSE deltas for deepmix_icl and tabpfn
    m6 = per_method_rmse(v6)
    m7 = per_method_rmse(v7)

    # Datasets present in both
    datasets = sorted(
        set((r["suite"], r["dataset"]) for r in v6)
        & set((r["suite"], r["dataset"]) for r in v7)
    )
    print(f"\nDatasets in both: {len(datasets)}")

    # Per-dataset mean RMSE delta for key methods
    key_methods = ["deepmix_icl", "tabpfn", "bkmr", "catboost", "super_learner", "lasso", "wqs"]
    print(f"\nPer-dataset Δ RMSE (v7 − v6), key methods:")
    print(f"{'Dataset':<28}", end="")
    for m in key_methods:
        print(f"{m[:10]:>12}", end="")
    print()
    for suite, ds in datasets:
        print(f"  {suite}/{ds:<20}"[:28].ljust(28), end="")
        for m in key_methods:
            if m not in m6 or m not in m7:
                print(f"{'—':>12}", end="")
                continue
            shared = [(suite, ds, s) for s in [0, 1, 2] if (suite, ds, s) in m6[m] and (suite, ds, s) in m7[m]]
            if not shared:
                print(f"{'—':>12}", end="")
                continue
            d6 = np.mean([m6[m][k] for k in shared])
            d7 = np.mean([m7[m][k] for k in shared])
            diff = d7 - d6
            print(f"{diff:+12.4f}", end="")
        print()

    # Per-method mean rank delta
    r6 = mean_rank(v6)
    r7 = mean_rank(v7)
    print(f"\nPer-method mean rank (top-15):")
    print(f"{'Method':<20} {'v6':>8} {'v7':>8} {'Δ':>8}")
    common_methods = sorted(set(r6) & set(r7), key=lambda m: r7.get(m, 99))
    for m in common_methods[:15]:
        delta = r7[m] - r6[m]
        print(f"{m:<20} {r6[m]:>8.2f} {r7[m]:>8.2f} {delta:>+8.2f}")

    # Ranking stability: Spearman correlation between v6 and v7 rankings
    common = sorted(set(r6) & set(r7))
    ranks6 = np.argsort(np.argsort([r6[m] for m in common]))
    ranks7 = np.argsort(np.argsort([r7[m] for m in common]))
    corr = np.corrcoef(ranks6, ranks7)[0, 1]
    print(f"\nSpearman rank correlation v6↔v7: {corr:.4f}")
    if corr > 0.95:
        print("  → Ranking preserved. Leakage fix does NOT alter method ordering.")
    elif corr > 0.85:
        print("  → Minor ranking shifts.")
    else:
        print("  → WARNING: significant ranking changes.")


if __name__ == "__main__":
    main()
