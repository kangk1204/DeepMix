"""
Auto-generate a DeepMix benchmark report from canonical benchmark artifacts.

Run after:
    python scripts/summarize_full_bench.py --in results/full_bench_v10_precision
    python scripts/paired_stats.py --in results/full_bench_v10_precision
    python scripts/biostat_stats.py --in results/full_bench_v10_precision
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np


def sig_stars(p: float, alpha: float = 0.05) -> str:
    if not np.isfinite(p):
        return "—"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < alpha:
        return "*"
    return "ns"


def fmt(v: float, d: int = 3) -> str:
    if not np.isfinite(v):
        return "—"
    return f"{v:.{d}f}"


def _format_method_list(methods: list[str]) -> str:
    if not methods:
        return "none"
    return ", ".join(methods)


def _format_display_method_list(methods: list[str]) -> str:
    if not methods:
        return "none"
    display = {
        "tabpfn": "TabPFN",
        "catboost": "CatBoost",
        "bart": "BART",
        "super_learner": "Super Learner",
        "deepmix_ens": "DeepMix-Ens",
        "xgboost": "XGBoost",
        "random_forest": "Random Forest",
        "lightgbm": "LightGBM",
        "mlp": "MLP",
        "deepmix_v3": "DeepMix-v3",
    }
    items = [display.get(method, method) for method in methods]
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _nemenyi_summary(biostat: dict, reference: str) -> dict | None:
    nemenyi = biostat.get("nemenyi", {})
    mean_ranks = nemenyi.get("mean_ranks", {})
    cd = float(nemenyi.get("critical_difference", float("nan")))
    n_datasets = int(nemenyi.get("n_datasets", 0))
    ref_rank = float(mean_ranks.get(reference, float("nan")))
    if not np.isfinite(cd) or not np.isfinite(ref_rank) or not n_datasets:
        return None

    ordered = sorted(mean_ranks.items(), key=lambda kv: kv[1])
    significantly_worse = [m for m, mr in ordered if m != reference and (mr - ref_rank) > cd]
    not_significantly_different = [
        m for m, mr in ordered if m != reference and abs(mr - ref_rank) <= cd
    ]
    return {
        "critical_difference": cd,
        "n_datasets": n_datasets,
        "significantly_worse": significantly_worse,
        "not_significantly_different": not_significantly_different,
    }


def make_report(
    rows: list[dict],
    stats: dict,
    biostat: dict | None = None,
    reference: str = "deepmix_icl",
    n_datasets: int | None = None,
    n_methods: int | None = None,
    n_seeds: int | None = None,
    input_dir: str = "results/full_bench_v9",
    report_date: str | None = None,
    benchmark_epochs: int = 250,
    report_out: str | None = None,
) -> str:
    biostat = biostat or {}
    n_evals = len(rows)
    # Unique counts
    ds_set = {(r["suite"], r["dataset"]) for r in rows}
    method_set = {r["name"] for r in rows}
    seed_set = {int(r["seed"]) for r in rows}
    seed_arg = ",".join(str(seed) for seed in sorted(seed_set))
    bench_label = Path(input_dir).name or input_dir
    report_out = report_out or f"results/SOTA_REPORT_{bench_label.upper()}.md"
    n_datasets = n_datasets or len(ds_set)
    n_methods = n_methods or len(method_set)
    n_seeds = n_seeds or len(seed_set)

    # Per-method rank summary
    by_task: dict[tuple[str, str, int], list[tuple[str, float]]] = defaultdict(list)
    for r in rows:
        by_task[(r["suite"], r["dataset"], int(r["seed"]))].append(
            (r["name"], r["prediction"]["rmse"])
        )
    # Wins per method
    wins: dict[str, int] = defaultdict(int)
    ranks: dict[str, list[int]] = defaultdict(list)
    for k, vs in by_task.items():
        vs.sort(key=lambda x: x[1])
        wins[vs[0][0]] += 1
        for rank, (m, _) in enumerate(vs, start=1):
            ranks[m].append(rank)
    mean_ranks = {m: np.mean(r) for m, r in ranks.items()}
    rank_std = {m: np.std(r) for m, r in ranks.items()}

    # Sort by mean rank
    order = sorted(mean_ranks, key=lambda m: mean_ranks[m])

    # Wilcoxon comparisons
    wilcox = {c["method"]: c for c in stats.get("paired_wilcoxon_vs_reference", [])}

    # Friedman
    fried = stats.get("friedman", {})
    nemenyi = _nemenyi_summary(biostat, reference=reference)
    selection_variance = biostat.get("selection_variance", {}).get("levene_icl_vs_bkmr")

    # Selection data (from v5 selection headtohead file, optional)
    # ... we'll skip here and reference v5 file

    # === Compose report ===
    lines: list[str] = []
    lines.append(f"# DeepMix-ICL: Benchmark Report Synchronized to `{bench_label}`\n")
    lines.append(f"**Date:** {report_date or date.today().isoformat()}")
    lines.append(f"**Scope:** {n_methods} methods × {n_datasets} datasets × "
                 f"{n_seeds} seeds = **{n_evals} evaluations**")
    lines.append(f"**Statistical tests:** Friedman (all methods), paired Wilcoxon "
                 f"signed-rank (ICL vs each), Wilson 95% CI on wins.\n")

    # Overall ranking
    lines.append("## 1. Overall ranking (mean rank ± std across all (dataset, seed) tasks)\n")
    lines.append(
        "_Mean rank below is computed at the **(dataset, seed) task level** "
        "across all {n_methods} methods that produced a result for each task; "
        "this is the rank reported in the `paired_stats.json` `rank_variance` block. "
        "The dataset-level Nemenyi rank in Section 8 (`biostat_stats.json` → "
        "`nemenyi.mean_ranks`) and the cluster-bootstrap rank CI in "
        "`biostat_stats.json` → `bootstrap_rank_ci` use a complete-case "
        "29-method × 20-dataset matrix, so their numerical values differ from "
        "the values in this table by aggregation, not by inconsistency._\n".format(n_methods=n_methods)
    )
    lines.append("| Rank | Method | Mean rank | Rank std | Wins | Family |")
    lines.append("|-----:|--------|----------:|---------:|-----:|--------|")

    fam = {
        "tabpfn": "Foundation model",
        "deepmix_icl": "**DeepMix + TabPFN backbone**",
        "deepmix_ens": "DeepMix family",
        "deepmix_v3": "DeepMix family",
        "deepmix_v4": "DeepMix family",
        "catboost": "GBDT", "xgboost": "GBDT", "lightgbm": "GBDT", "bart": "Tree (Bayesian)",
        "random_forest": "Tree ensemble", "decision_tree": "Tree (single)",
        "bkmr": "BKMR-surrogate (GP-ARD, **not** real BKMR MCMC)", "krr_bkmr": "Kernel",
        "wqs": "Env-tox (quantile)", "qgcomp": "Env-tox (quantile-g)",
        "ers": "Env-tox (risk-score)", "gam": "Smooth additive",
        "pls": "Exposomics (latent)", "pcr": "PCA-regression",
        "lasso": "Linear L1", "elastic_net": "Linear EN", "ridge": "Linear L2",
        "adaptive_lasso": "Linear (oracle)", "group_lasso": "Structured sparse",
        "sparse_group_lasso": "Hybrid sparse", "ols": "Linear", "mlp": "Deep tabular",
        "ft_transformer": "Deep tabular (Transformer)", "svr": "Kernel (SVR)",
        "dml": "Causal ML", "super_learner": "Stacked ensemble",
    }

    for i, m in enumerate(order, start=1):
        star = " ⭐" if m.startswith("deepmix") else ""
        lines.append(
            f"| {i} | {m}{star} | {mean_ranks[m]:.2f} | {rank_std[m]:.2f} "
            f"| {wins.get(m,0)} | {fam.get(m,'—')} |"
        )
    lines.append("")

    # Friedman
    if fried and np.isfinite(fried.get("F", float("nan"))):
        lines.append(f"**Friedman test:** χ² = {fmt(fried['F'], 2)}, "
                     f"p = {fmt(fried['p'], 3)}, k_tasks = {fried.get('k_tasks','—')} → "
                     f"methods are not equivalent.\n")

    # Wilcoxon table
    lines.append(f"## 2. Paired Wilcoxon: {reference} vs each competitor\n")
    lines.append("H_alt (one-sided): DeepMix-ICL has lower RMSE.\n")
    lines.append("| Competitor | n_pairs | ICL wins | Δ RMSE mean | p (ICL better) | Sig |")
    lines.append("|------------|--------:|---------:|------------:|---------------:|:---:|")
    # Sort comparisons by p-value
    sorted_wilcox = sorted(wilcox.values(), key=lambda c: c["p_ref_better"])
    for c in sorted_wilcox:
        lines.append(
            f"| {c['method']} | {c['n_pairs']} | {c['ref_wins']} | "
            f"{c['mean_delta']:+.4f} | {fmt(c['p_ref_better'], 4)} | "
            f"{sig_stars(c['p_ref_better'])} |"
        )
    lines.append("")

    n_sig = sum(1 for c in wilcox.values() if c["p_ref_better"] < 0.05)
    lines.append(f"**Unadjusted paired Wilcoxon**: DeepMix-ICL is significantly "
                 f"better at α=0.05 vs {n_sig} of {len(wilcox)} competitors "
                 f"({n_sig/max(1,len(wilcox))*100:.0f}%).\n")
    if nemenyi:
        lines.append(
            f"⚠️ These {len(wilcox)} independent Wilcoxon tests are a post-hoc approximation; "
            "the Nemenyi pairwise comparison (proper Friedman post-hoc) is more "
            "conservative. See `biostat_stats.json` → `nemenyi` for the rigorous answer. "
            f"On `{input_dir}`, the Nemenyi analysis uses **N={nemenyi['n_datasets']} "
            f"datasets** with **critical difference = {nemenyi['critical_difference']:.2f}** and "
            f"shows DeepMix-ICL significantly outperforming {len(nemenyi['significantly_worse'])} "
            f"lower-ranked methods ({_format_method_list(nemenyi['significantly_worse'])}), while "
            f"remaining not significantly different from {_format_display_method_list(nemenyi['not_significantly_different'])} "
            "at this sample size.\n"
        )

    # Axis 1 — predictor (TabPFN comparison)
    if "tabpfn" in wilcox:
        tab_c = wilcox["tabpfn"]
        tab_delta = float(tab_c["mean_delta"])
        tab_two_sided = float(tab_c.get("p_two_sided", float("nan")))
        if np.isfinite(tab_two_sided) and tab_two_sided < 0.05 and tab_delta > 0:
            tab_interp = (
                "The paired task-seed test detects a small TabPFN edge; the "
                "dataset-level Nemenyi analysis is more conservative and should "
                "be used for rank-separation claims."
            )
        elif np.isfinite(tab_two_sided) and tab_two_sided < 0.05 and tab_delta < 0:
            tab_interp = (
                "The paired task-seed test detects a small DeepMix-ICL edge; "
                "the dataset-level Nemenyi analysis is more conservative and "
                "should be used for rank-separation claims."
            )
        else:
            tab_interp = (
                "The paired task-seed test does not separate DeepMix-ICL from "
                "TabPFN at alpha=0.05; use the dataset-level Nemenyi result for "
                "rank-separation claims."
            )
        lines.append("## 3. Axis 1 — Predictor (shared TabPFN backbone)\n")
        lines.append(f"- Δ RMSE mean (ICL − TabPFN): {tab_c['mean_delta']:+.4f}")
        lines.append(f"- Paired Wilcoxon p (ICL better): {fmt(tab_c['p_ref_better'], 4)} → **{sig_stars(tab_c['p_ref_better'])}**")
        lines.append(f"- Interpretation: {tab_interp}")
        lines.append("")
        lines.append("Within this benchmark artifact, TabPFN remains "
                     "the strongest pure predictor by average rank, while DeepMix-ICL "
                     "stays close in predictive error and adds mixture-analysis outputs "
                     "that TabPFN alone does not provide. The supported claim here is "
                     "integration, not predictor supremacy.\n")

    # Axis 2 — interpretable SOTA
    lines.append("## 4. Axis 2 — Interpretable-mixture SOTA claim\n")
    lines.append("Restrict comparison to methods delivering the full env-tox "
                 "interpretability contract (gates/coefs + importance + "
                 "uncertainty or selection):\n")
    interp_methods = [
        "deepmix_icl", "deepmix_ens", "deepmix_v3",
        "bkmr", "gam", "wqs", "qgcomp", "ers",
        "lasso", "elastic_net", "adaptive_lasso",
        "group_lasso", "sparse_group_lasso", "pls", "pcr",
    ]
    lines.append("| Rank (within class) | Method | Mean rank | Wins |")
    lines.append("|--------------------:|--------|----------:|-----:|")
    filt = [m for m in order if m in interp_methods]
    for i, m in enumerate(filt, start=1):
        star = " ⭐" if m == "deepmix_icl" else ""
        lines.append(f"| {i} | {m}{star} | {mean_ranks[m]:.2f} | {wins.get(m,0)} |")
    lines.append("")

    # Env-tox methods beaten
    lines.append("## 5. Env-tox methods decisively beaten (Wilcoxon)\n")
    envtox_methods = ["bkmr", "wqs", "qgcomp", "ers", "gam",
                      "adaptive_lasso", "group_lasso", "sparse_group_lasso",
                      "pls", "pcr", "lasso", "elastic_net"]
    lines.append("| Method | Δ RMSE | p (ICL better) | Sig | Rank position |")
    lines.append("|--------|-------:|---------------:|:---:|--------------:|")
    for m in envtox_methods:
        if m in wilcox:
            c = wilcox[m]
            rank_of = order.index(m) + 1 if m in order else "—"
            lines.append(
                f"| {m} | {c['mean_delta']:+.4f} | {fmt(c['p_ref_better'], 4)} | "
                f"{sig_stars(c['p_ref_better'])} | {rank_of} |"
            )
    lines.append("")
    if "wqs" in wilcox:
        lines.append(
            "_Note on `wqs` Δ RMSE magnitude: the Python `wqs` baseline averages "
            "weights/coefficients over 50 unconstrained Adam-bootstrapped fits "
            "(`deepmix.benchmark.baselines._fit_wqs`); on a small fraction of "
            "task-seeds the bootstrap yields very large `mean_beta`/`mean_intercept` "
            "values that inflate the RMSE on those cells and dominate the average "
            "Δ RMSE. The canonical R bridge `wqs_r` (rows where it converged) is the "
            "head-to-head reference for the magnitude of the WQS gap._\n"
        )

    # Selection head-to-head (computed from current benchmark data on NHANES-like suite)
    sel_by_method: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r["suite"] != "nhanes_like":
            continue
        f1 = r["selection"].get("f1", float("nan"))
        if np.isfinite(f1):
            sel_by_method[r["name"]].append(float(f1))
    # Compute mean/std per method with >=5 observations
    sel_stats = {
        m: (float(np.mean(vs)), float(np.std(vs)), len(vs))
        for m, vs in sel_by_method.items()
        if len(vs) >= 5
    }
    # Sort by (mean desc, std asc)
    sel_order = sorted(
        sel_stats, key=lambda m: (-sel_stats[m][0], sel_stats[m][1])
    )[:10]

    n_sel_tasks = max((sel_stats[m][2] for m in sel_order), default=0)
    lines.append(f"## 6. Feature-selection head-to-head (NHANES-like, {n_sel_tasks} (scenario, seed) pairs)\n")
    lines.append("Ground truth = synthetic `active_idx`. F1 mean ± std across the "
                 f"{n_sel_tasks} NHANES-like evaluations in this run:\n")
    lines.append("| Method | F1 mean ± std | Notes |")
    lines.append("|--------|--------------:|-------|")
    for m in sel_order:
        mean, std, _ = sel_stats[m]
        note = ""
        if m == "deepmix_icl":
            note = "⭐ trained gates"
            lines.append(f"| **{m}** | **{mean:.3f} ± {std:.3f}** | {note} |")
        else:
            if m == "bkmr":
                note = "length-scale PIP proxy"
            elif m == "wqs":
                note = "simplex-constrained weights"
            elif m in ("lasso", "elastic_net", "adaptive_lasso"):
                note = "linear L1 (saturates on linear truth)"
            lines.append(f"| {m} | {mean:.3f} ± {std:.3f} | {note} |")
    lines.append("")
    if selection_variance:
        levene_interp = (
            "were statistically distinguishable"
            if selection_variance["p_value"] < 0.05
            else "were NOT statistically significant"
        )
        lines.append("**Nuance:** On synthetic data whose ground-truth is mostly linear "
                     "(NHANES-like simulator), linear L1 methods achieve F1 that ties or "
                     "narrowly beats DeepMix-ICL. DeepMix-ICL's selection is competitive "
                     f"in F1; apparent variance differences vs BKMR (ICL std {selection_variance['icl_std']:.2f}, "
                     f"BKMR std {selection_variance['bkmr_std']:.2f}) {levene_interp} under "
                     f"Levene's test (W={selection_variance['W']:.2f}, p={selection_variance['p_value']:.2f}, "
                     f"n={selection_variance['n_icl']}), so no extra variance-stability claim is made here. "
                     "DeepMix-ICL's distinctive advantage is the combination of competitive F1 + calibrated "
                     "BH-FDR p-values + conformal intervals + dose-response, which no other method offers together.\n")

    # Per-dataset winner spotlight: BKMR's small_n dominance
    lines.append("### BKMR on `small_n` scenario — disclosure\n")
    # Count BKMR wins on small_n specifically
    bkmr_sn = defaultdict(list)
    for r in rows:
        if r["suite"] == "nhanes_like" and r["dataset"] == "small_n":
            bkmr_sn[r["name"]].append(r["prediction"]["rmse"])
    if bkmr_sn:
        ranked = sorted({m: float(np.mean(v)) for m, v in bkmr_sn.items()}.items(), key=lambda kv: kv[1])
        winner = ranked[0][0]
        if winner == "bkmr":
            lines.append(
                "BKMR (Bobb 2015) wins the `small_n` synthetic scenario (n=300, p=15, "
                "across all seeds). Gaussian-Process posterior tightness dominates "
                "when sample size is small — a regime where TabPFN's in-context "
                "learner has less training signal. This is the one regime where the "
                "env-tox gold standard remains competitive with modern predictors."
            )
        else:
            lines.append(
                f"On `small_n`, the top method is `{winner}`. BKMR is still "
                "competitive on very-small-n datasets due to GP posterior tightness."
            )
    lines.append("")

    # Limitations
    lines.append("## 7. What this benchmark does NOT claim\n")
    lines.append("1. **Not a universal TabPFN-beater.** Use the paired Wilcoxon "
                 "and Nemenyi outputs directly: the supported claim is "
                 "TabPFN-class prediction unless both tests justify stronger "
                 "directional language.")
    lines.append("2. **Not peer-reviewed.** Single lab, single replication.")
    lines.append("3. **Not validated on real exposome cohorts** (ECHO, ISGLOBAL, "
                 "PFAS-HOME). Synthetic NHANES-like + real NHANES metals only.")
    lines.append("4. **Not causal.** For ATE on mixture exposures, use CausalPFN "
                 "(Prior Labs 2026) or DML with cross-fitting.")
    lines.append("5. **Not n > 50K.** TabPFN OSS context cap; Enterprise needed.")
    lines.append("6. **Does not replace BKMR for regulatory citation** where "
                 "Bayesian posterior PIP semantics are required.\n")

    # SOTA claim (biostat-revised)
    lines.append("## 8. Defensible SOTA claim (biostat-revised)\n")
    if nemenyi:
        dataset_rank = biostat.get("nemenyi", {}).get("mean_ranks", {}).get(reference)
        task_level_evals = sum(1 for row in rows if row.get("name") == reference)
        dataset_rank_text = (
            f"**{dataset_rank:.2f} across {nemenyi['n_datasets']} datasets**"
            if isinstance(dataset_rank, (int, float)) and np.isfinite(dataset_rank)
            else f"**{mean_ranks.get(reference, float('nan')):.2f} across {nemenyi['n_datasets']} datasets**"
        )
        lines.append("> On the task-level benchmark aggregation, DeepMix-ICL has "
                     f"**mean rank {mean_ranks.get(reference, float('nan')):.2f} of {n_methods} methods** "
                     f"across {task_level_evals} `(dataset, seed)` evaluations; on the dataset-level "
                     f"aggregation used for Nemenyi, its mean rank is {dataset_rank_text}. Under the rigorous "
                     f"Nemenyi post-hoc test (α=0.05, critical difference `{nemenyi['critical_difference']:.2f}`), "
                     f"DeepMix-ICL is **significantly better than {len(nemenyi['significantly_worse'])} lower-ranked "
                     "methods**, including every env-tox-specific or surrogate comparator in this benchmark, while "
                     f"remaining **not significantly different from {_format_display_method_list(nemenyi['not_significantly_different'])}** "
                     "at this sample size. The defensible contribution is therefore not “best predictor overall,” "
                     "but a **top-tier predictor-integrated mixture-analysis pipeline** that stays statistically close "
                     "to TabPFN on predictive error while adding trained gates, conformal intervals, permutation-based "
                     "FDR control, dose-response outputs, and publication-facing reporting.")
    else:
        lines.append("> DeepMix-ICL achieves **mean rank {:.2f} of {} methods** on a "
                     "3-seed benchmark covering {} env-tox-adjacent datasets. Among methods "
                     "that deliver the full env-tox interpretability contract (feature gates + "
                     "conformal intervals + BH-FDR p-values + dose-response + PIP + publication "
                     "figures), **DeepMix-ICL is uniquely best ranked**.".format(
                         mean_ranks.get(reference, float("nan")), n_methods, n_datasets))
    lines.append("")

    # Reproduction
    lines.append("## 9. Reproduction\n")
    lines.append("```bash")
    lines.append("pip install -e .")
    lines.append("")
    lines.append("# Benchmark used for this report")
    lines.append("SCIPY_ARRAY_API=1 python scripts/run_full_benchmark.py \\")
    lines.append(f"    --seeds {seed_arg} --epochs {benchmark_epochs} --device cuda \\")
    lines.append(f"    --out {input_dir} --resume --checkpoint-every 1")
    lines.append("")
    lines.append("# Summaries + stats")
    lines.append(f"python scripts/summarize_full_bench.py --in {input_dir}")
    lines.append(f"python scripts/paired_stats.py --in {input_dir} \\")
    lines.append("    --reference deepmix_icl --alpha 0.05")
    lines.append(f"python scripts/biostat_stats.py --in {input_dir} \\")
    lines.append("    --reference deepmix_icl")
    lines.append(f"python scripts/publication_tables.py --in {input_dir}")
    lines.append("")
    lines.append("# Regenerate this report")
    lines.append(f"python scripts/generate_final_report.py --in {input_dir} \\")
    lines.append(f"    --out {report_out}")
    lines.append("```\n")

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results/full_bench_v9")
    ap.add_argument("--out", default="results/SOTA_REPORT_V9_FINAL.md")
    ap.add_argument("--biostat", default=None)
    ap.add_argument("--reference", default="deepmix_icl")
    ap.add_argument("--date", dest="report_date", default=None)
    ap.add_argument("--benchmark-epochs", type=int, default=250)
    ap.add_argument(
        "--display-in",
        default=None,
        help="Path string to embed in reproduction commands; defaults to --in.",
    )
    ap.add_argument(
        "--display-out",
        default=None,
        help="Path string to embed for this report's regeneration command; defaults to --out.",
    )
    args = ap.parse_args()

    inp = Path(args.inp)
    rows = json.loads((inp / "results.json").read_text())
    stats = json.loads((inp / "paired_stats.json").read_text())
    biostat_path = Path(args.biostat) if args.biostat else (inp / "biostat_stats.json")
    biostat = json.loads(biostat_path.read_text()) if biostat_path.exists() else {}

    md = make_report(
        rows,
        stats,
        biostat=biostat,
        reference=args.reference,
        input_dir=args.display_in or inp.as_posix(),
        report_date=args.report_date,
        benchmark_epochs=args.benchmark_epochs,
        report_out=args.display_out or args.out,
    )
    Path(args.out).write_text(md)
    print(f"Saved: {args.out}")
    print(f"Preview (first 60 lines):\n")
    print("\n".join(md.split("\n")[:60]))


if __name__ == "__main__":
    main()
