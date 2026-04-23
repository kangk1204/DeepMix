"""
Summarize the full benchmark (`scripts/run_full_benchmark.py`).
Groups results by (suite, dataset) and produces:
  * SUMMARY.md with per-dataset ranking tables
  * Overall rank-aggregate table (Borda count) across all datasets
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DEEPMIX_NAMES = {"deepmix", "deepmix_v3", "deepmix_ens", "deepmix_v4", "deepmix_icl"}


def summarize(rows: list[dict]) -> str:
    by_task: dict[tuple[str, str], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_task[(r["suite"], r["dataset"])][r["name"]].append(r)

    lines: list[str] = ["# DeepMix Full Benchmark — Final Report\n"]
    lines.append(f"Methods compared per dataset: up to {max(len(m) for m in by_task.values()) if by_task else 0}  |  Datasets: {len(by_task)}\n")

    # Per-dataset ranking
    rank_table: dict[str, list[int]] = defaultdict(list)  # method -> list of ranks
    wins: dict[str, int] = defaultdict(int)

    for (suite, ds), methods in sorted(by_task.items()):
        ranked = sorted(methods.items(), key=lambda kv: np.mean([r["prediction"]["rmse"] for r in kv[1]]))
        lines.append(f"## {suite} / {ds}")
        lines.append("")
        lines.append("| # | Method | RMSE ± std | R² | AUROC-sel | F1-sel | Time (s) |")
        lines.append("|--:|--------|-----------:|---:|----------:|-------:|---------:|")
        for rank, (m, rs) in enumerate(ranked, start=1):
            rmse = np.mean([r["prediction"]["rmse"] for r in rs])
            rmse_std = np.std([r["prediction"]["rmse"] for r in rs])
            r2 = np.mean([r["prediction"]["r2"] for r in rs])
            auroc = np.mean([r["selection"].get("auroc_selection", np.nan) for r in rs])
            f1 = np.mean([r["selection"].get("f1", np.nan) for r in rs])
            tm = np.mean([r["compute"]["train_time_sec"] for r in rs])
            mark = " ⭐" if m in DEEPMIX_NAMES else ""
            lines.append(
                f"| {rank} | {m}{mark} | {rmse:.3f} ± {rmse_std:.3f} | {r2:+.3f} "
                f"| {auroc:.3f} | {f1:.3f} | {tm:.1f} |"
            )
            rank_table[m].append(rank)
        lines.append("")
        if ranked:
            winner = ranked[0][0]
            wins[winner] += 1

    # Overall rank aggregate (mean rank, lower is better)
    lines.append("## Overall rank-aggregate across all datasets\n")
    lines.append("Lower mean rank = better predictive performance overall.\n")
    lines.append("| Method | Mean rank | #Wins | Datasets evaluated |")
    lines.append("|--------|----------:|------:|-------------------:|")
    overall = sorted(rank_table.items(), key=lambda kv: np.mean(kv[1]))
    for m, ranks in overall:
        mark = " ⭐" if m in DEEPMIX_NAMES else ""
        lines.append(f"| {m}{mark} | {np.mean(ranks):.2f} | {wins.get(m, 0)} | {len(ranks)} |")

    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", default="results/full_bench")
    args = p.parse_args()

    inp = Path(args.inp)
    rows = json.loads((inp / "results.json").read_text())
    print(f"Loaded {len(rows)} evaluations")

    md = summarize(rows)
    (inp / "SUMMARY.md").write_text(md)
    print(md[:2000])
    print("...")
    print(f"\nSaved: {inp / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
