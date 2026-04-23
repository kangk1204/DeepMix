"""
Summarize a completed NHANES-like benchmark: aggregate across seeds, compute
per-scenario ranking tables, compute mean reduction in RMSE/improvement in
R² vs best baseline, and emit both a markdown summary and a matplotlib plot.

Usage:
    python scripts/summarize_benchmark.py --in results/nhanes_like/final
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DEEPMIX_NAMES = {"deepmix", "deepmix_v3", "deepmix_ens"}


def aggregate(rows: list[dict]) -> dict:
    by_scen: dict[str, dict[str, list[dict]]] = {}
    for r in rows:
        by_scen.setdefault(r["scenario"], {}).setdefault(r["name"], []).append(r)
    summary: dict[str, dict[str, dict]] = {}
    for scen, methods in by_scen.items():
        summary[scen] = {}
        for m, rs in methods.items():
            summary[scen][m] = {
                "rmse": float(np.mean([r["prediction"]["rmse"] for r in rs])),
                "rmse_std": float(np.std([r["prediction"]["rmse"] for r in rs])),
                "r2": float(np.mean([r["prediction"]["r2"] for r in rs])),
                "f1": float(np.mean([r["selection"]["f1"] for r in rs])),
                "sens": float(np.mean([r["selection"].get("sensitivity", float("nan")) for r in rs])),
                "spec": float(np.mean([r["selection"]["specificity"] for r in rs])),
                "auroc_sel": float(np.mean([r["selection"]["auroc_selection"] for r in rs])),
                "time": float(np.mean([r["compute"]["train_time_sec"] for r in rs])),
                "n_seeds": len(rs),
            }
    return summary


def make_markdown(summary: dict) -> str:
    lines: list[str] = [
        "# DeepMix NHANES-like Benchmark — Final Report",
        "",
        f"Methods compared: {len(next(iter(summary.values())))}  |  "
        f"Scenarios: {len(summary)}",
        "",
    ]
    for scen, methods in summary.items():
        ranked = sorted(methods.items(), key=lambda kv: kv[1]["rmse"])
        best = ranked[0][0]
        is_deepmix_best = best in DEEPMIX_NAMES

        lines.append(f"## Scenario: {scen}")
        lines.append("")
        lines.append(f"Best method: **{best}** (RMSE={methods[best]['rmse']:.4f})"
                     + ("  ✅ DeepMix wins" if is_deepmix_best else ""))
        lines.append("")
        lines.append("| Method | RMSE ± std | R² | F1 | Sens | Spec | AUROC-sel | Time (s) |")
        lines.append("|--------|------------|----|----|------|------|-----------|----------|")
        for m, v in ranked:
            flag = " ⭐" if m in DEEPMIX_NAMES else ""
            lines.append(
                f"| {m}{flag} | {v['rmse']:.3f} ± {v['rmse_std']:.3f} "
                f"| {v['r2']:.3f} | {v['f1']:.3f} | {v['sens']:.3f} "
                f"| {v['spec']:.3f} | {v['auroc_sel']:.3f} | {v['time']:.1f} |"
            )
        lines.append("")

        # DeepMix vs best non-deepmix baseline
        deepmix_ranks = {m: i for i, (m, _) in enumerate(ranked) if m in DEEPMIX_NAMES}
        non_dm = [(m, v) for m, v in ranked if m not in DEEPMIX_NAMES]
        if non_dm and deepmix_ranks:
            best_nonmk = non_dm[0][0]
            best_nonmk_rmse = non_dm[0][1]["rmse"]
            for m, rank in sorted(deepmix_ranks.items(), key=lambda kv: kv[1]):
                dm_rmse = methods[m]["rmse"]
                pct = 100 * (best_nonmk_rmse - dm_rmse) / best_nonmk_rmse
                lines.append(f"- {m}: RMSE improvement over best baseline ({best_nonmk}): "
                             f"**{pct:+.2f}%**  ({best_nonmk_rmse:.3f} → {dm_rmse:.3f})")
            lines.append("")

    # Overall
    lines.append("## Overall ranking (lower mean RMSE across scenarios = better)")
    lines.append("")
    method_rmses: dict[str, list[float]] = {}
    for scen, methods in summary.items():
        for m, v in methods.items():
            method_rmses.setdefault(m, []).append(v["rmse"])
    overall = sorted(method_rmses.items(), key=lambda kv: np.mean(kv[1]))
    lines.append("| Method | Mean RMSE |")
    lines.append("|--------|-----------|")
    for m, rs in overall:
        flag = " ⭐" if m in DEEPMIX_NAMES else ""
        lines.append(f"| {m}{flag} | {np.mean(rs):.3f} |")
    return "\n".join(lines)


def make_plot(summary: dict, out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    scenarios = list(summary.keys())
    methods = sorted({m for s in summary.values() for m in s.keys()})
    fig, axes = plt.subplots(1, len(scenarios), figsize=(4 * len(scenarios), 5), sharey=False)
    if len(scenarios) == 1:
        axes = [axes]
    for ax, scen in zip(axes, scenarios):
        ranked = sorted(summary[scen].items(), key=lambda kv: kv[1]["rmse"])
        names = [m for m, _ in ranked]
        rmse = [v["rmse"] for _, v in ranked]
        stds = [v["rmse_std"] for _, v in ranked]
        colors = ["#e74c3c" if m in DEEPMIX_NAMES else "#34495e" for m in names]
        y = np.arange(len(names))
        ax.barh(y, rmse, xerr=stds, color=colors, edgecolor="white", linewidth=0.5)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=9)
        ax.set_title(f"Scenario: {scen}\n(lower RMSE = better)")
        ax.set_xlabel("Test RMSE (mean ± std over seeds)")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)
    plt.suptitle("DeepMix vs Baselines — NHANES-like Benchmark", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", default="results/nhanes_like/final")
    args = parser.parse_args()

    inp = Path(args.inp)
    results_file = inp / "results.json"
    with results_file.open() as f:
        rows = json.load(f)

    summary = aggregate(rows)
    md = make_markdown(summary)
    (inp / "SUMMARY.md").write_text(md)
    print(md)
    print(f"\nSaved: {inp / 'SUMMARY.md'}")

    make_plot(summary, inp / "rmse_comparison.png")
    if (inp / "rmse_comparison.png").exists():
        print(f"Plot: {inp / 'rmse_comparison.png'}")


if __name__ == "__main__":
    main()
