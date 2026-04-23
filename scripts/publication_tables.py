"""
Publication-ready LaTeX and markdown tables from canonical benchmark results.

Outputs:
- results/<dir>/PUBLICATION_TABLE_1_ranking.tex/md - Main ranking (top 15)
- results/<dir>/PUBLICATION_TABLE_2_env_tox.tex/md - Env-tox methods vs DeepMix-ICL
- results/<dir>/PUBLICATION_TABLE_3_per_dataset.tex/md - Per-dataset RMSE matrix

Styled for IEEE / Nature-style tables.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def sig_mark(p: float) -> str:
    if p < 0.001:
        return "$^{***}$"
    if p < 0.01:
        return "$^{**}$"
    if p < 0.05:
        return "$^{*}$"
    return ""


def _method_display(m: str) -> str:
    display = {
        "deepmix_icl": r"\textbf{DeepMix-ICL}",
        "deepmix_ens": "DeepMix-Ens",
        "deepmix_v3": "DeepMix-v3",
        "deepmix_v4": "DeepMix-v4 (prior)",
        "tabpfn": "TabPFN",
        "catboost": "CatBoost",
        "xgboost": "XGBoost",
        "lightgbm": "LightGBM",
        "bart": "BART",
        "random_forest": "Random Forest",
        "decision_tree": "Decision Tree",
        "bkmr": "BKMR-surrogate (GP-ARD)",
        "krr_bkmr": "KRR",
        "wqs": "WQS",
        "qgcomp": "qgcomp",
        "ers": "ERS",
        "gam": "GAM",
        "pls": "PLS",
        "pcr": "PCR",
        "lasso": "Lasso",
        "elastic_net": "Elastic Net",
        "ridge": "Ridge",
        "adaptive_lasso": "Adaptive Lasso",
        "group_lasso": "Group Lasso",
        "sparse_group_lasso": "Sparse GL",
        "ols": "OLS",
        "mlp": "MLP",
        "ft_transformer": "FT-Transformer",
        "svr": "SVR",
        "dml": "DML (LinearDML)",
        "super_learner": "Super Learner",
    }
    return display.get(m, m)


def _method_cite(m: str) -> str:
    cites = {
        "bkmr": "GP-ARD surrogate of Bobb et al., 2015 — not real MCMC",
        "wqs": "Carrico et al., 2015",
        "qgcomp": "Keil et al., 2020",
        "ers": "Park et al., 2014",
        "gam": "Hastie \\& Tibshirani, 1986",
        "lasso": "Tibshirani, 1996",
        "elastic_net": "Zou \\& Hastie, 2005",
        "adaptive_lasso": "Zou, 2006",
        "group_lasso": "Yuan \\& Lin, 2006",
        "sparse_group_lasso": "Simon et al., 2013",
        "pls": "Wold, 1966",
        "pcr": "Massy, 1965",
        "bart": "Chipman et al., 2010",
        "random_forest": "Breiman, 2001",
        "xgboost": "Chen \\& Guestrin, 2016",
        "catboost": "Prokhorenkova et al., 2018",
        "lightgbm": "Ke et al., 2017",
        "ft_transformer": "Gorishniy et al., 2021",
        "tabpfn": "Hollmann et al., 2025",
        "dml": "Chernozhukov et al., 2018",
        "super_learner": "van der Laan et al., 2007",
        "deepmix_icl": "\\textbf{This work}",
    }
    return cites.get(m, "—")


def write_table1_ranking(rows: list[dict], stats: dict, out_dir: Path) -> None:
    """Main ranking table — top 15 methods with mean RMSE rank ± std."""
    by_task = defaultdict(list)
    for r in rows:
        by_task[(r["suite"], r["dataset"], int(r["seed"]))].append(
            (r["name"], r["prediction"]["rmse"])
        )
    ranks = defaultdict(list)
    wins = defaultdict(int)
    for vs in by_task.values():
        vs.sort(key=lambda x: x[1])
        wins[vs[0][0]] += 1
        for rank, (m, _) in enumerate(vs, start=1):
            ranks[m].append(rank)
    mean_r = {m: np.mean(r) for m, r in ranks.items()}
    std_r = {m: np.std(r) for m, r in ranks.items()}
    order = sorted(mean_r, key=lambda m: mean_r[m])[:15]

    wilcox = {c["method"]: c for c in stats.get("paired_wilcoxon_vs_reference", [])}

    n_datasets = len({(r["suite"], r["dataset"]) for r in rows})
    n_seeds = len({int(r["seed"]) for r in rows})

    # LaTeX
    tex = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Overall method ranking on {n_datasets}-dataset benchmark, "
        rf"{n_seeds} seeds. Paired Wilcoxon significance vs DeepMix-ICL "
        r"($^{*}\!p<0.05$, $^{**}\!p<0.01$, $^{***}\!p<0.001$).}",
        r"\begin{tabular}{rlccrc}",
        r"\hline",
        r"\# & Method & Mean Rank & Rank SD & Wins & Citation \\",
        r"\hline",
    ]
    md = [
        "# Publication Table 1 — Overall Ranking\n",
        "3-seed paired Wilcoxon vs **DeepMix-ICL** (one-sided).\n",
        "| # | Method | Mean Rank | Rank SD | Wins | Citation |",
        "|--:|--------|----------:|--------:|-----:|----------|",
    ]
    for i, m in enumerate(order, start=1):
        sig = ""
        if m in wilcox and wilcox[m]["p_ref_better"] < 0.05:
            sig = sig_mark(wilcox[m]["p_ref_better"])
        cite = _method_cite(m)
        display = _method_display(m)
        tex.append(
            f"{i} & {display}{sig} & {mean_r[m]:.2f} & {std_r[m]:.2f} & {wins.get(m,0)} & {cite} \\\\"
        )
        sig_md = sig.replace("$", "").replace("^{", "").replace("}", "") if sig else ""
        md.append(
            f"| {i} | {display.replace('textbf','').replace('\\','').replace('{','').replace('}','')} {sig_md}"
            f" | {mean_r[m]:.2f} | {std_r[m]:.2f} | {wins.get(m,0)} | {cite.replace('\\\\', '')} |"
        )
    tex.extend([r"\hline", r"\end{tabular}", r"\end{table}"])

    (out_dir / "PUBLICATION_TABLE_1_ranking.tex").write_text("\n".join(tex) + "\n")
    (out_dir / "PUBLICATION_TABLE_1_ranking.md").write_text("\n".join(md) + "\n")


def write_table2_envtox(rows: list[dict], stats: dict, out_dir: Path) -> None:
    """Env-tox methods vs DeepMix-ICL — head-to-head table."""
    wilcox = {c["method"]: c for c in stats.get("paired_wilcoxon_vs_reference", [])}
    envtox = ["bkmr", "wqs", "qgcomp", "ers", "gam",
              "adaptive_lasso", "group_lasso", "sparse_group_lasso",
              "pls", "pcr", "lasso", "elastic_net"]
    envtox = [m for m in envtox if m in wilcox]

    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Environmental toxicology methods head-to-head vs DeepMix-ICL. "
        r"Paired Wilcoxon signed-rank test (one-sided, H$_1$: ICL better).}",
        r"\begin{tabular}{lrrcr}",
        r"\hline",
        r"Method & $\Delta$RMSE & $n$ pairs & $p$-value & Citation \\",
        r"\hline",
    ]
    md = [
        "# Publication Table 2 — Env-tox Head-to-Head\n",
        "| Method | ΔRMSE | n pairs | p-value | Citation |",
        "|--------|------:|--------:|--------:|----------|",
    ]
    for m in envtox:
        c = wilcox[m]
        sig = sig_mark(c["p_ref_better"])
        tex.append(
            f"{_method_display(m)} & {c['mean_delta']:+.4f} & {c['n_pairs']} & "
            f"{c['p_ref_better']:.1e}{sig} & {_method_cite(m)} \\\\"
        )
        md_sig = "***" if c["p_ref_better"] < 0.001 else ("**" if c["p_ref_better"] < 0.01 else ("*" if c["p_ref_better"] < 0.05 else ""))
        md.append(
            f"| {m} | {c['mean_delta']:+.4f} | {c['n_pairs']} | "
            f"{c['p_ref_better']:.1e} {md_sig} | {_method_cite(m).replace('\\\\', '')} |"
        )
    tex.extend([r"\hline", r"\end{tabular}", r"\end{table}"])

    (out_dir / "PUBLICATION_TABLE_2_envtox.tex").write_text("\n".join(tex) + "\n")
    (out_dir / "PUBLICATION_TABLE_2_envtox.md").write_text("\n".join(md) + "\n")


def write_table3_per_dataset(rows: list[dict], out_dir: Path) -> None:
    """Per-dataset RMSE for a curated shortlist of top methods."""
    shortlist = [
        "deepmix_icl", "tabpfn", "deepmix_ens",
        "catboost", "xgboost", "bart",
        "bkmr", "gam", "wqs", "qgcomp", "lasso",
    ]
    by_task = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["name"] in shortlist:
            by_task[(r["suite"], r["dataset"])][r["name"]].append(r["prediction"]["rmse"])

    datasets = sorted(by_task.keys())
    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Per-dataset RMSE (mean ± SD across 3 seeds). "
        r"\textbf{Bold} = best method for that dataset.}",
        r"\tiny",
        r"\begin{tabular}{l" + "c" * len(shortlist) + "}",
        r"\hline",
        r"Dataset & " + " & ".join([_method_display(m) for m in shortlist]) + r" \\",
        r"\hline",
    ]
    md = [
        "# Publication Table 3 — Per-dataset RMSE (mean ± SD over 3 seeds)\n",
        "| Dataset | " + " | ".join(shortlist) + " |",
        "|---------|" + "|".join(["-----:"] * len(shortlist)) + "|",
    ]
    for suite, ds in datasets:
        rmses = {m: np.mean(vs) for m, vs in by_task[(suite, ds)].items() if vs}
        stds = {m: np.std(vs) for m, vs in by_task[(suite, ds)].items() if vs}
        if not rmses:
            continue
        best_method = min(rmses, key=rmses.get)
        name = f"{suite}/{ds}"
        cells_tex, cells_md = [], []
        for m in shortlist:
            if m in rmses:
                cell = f"{rmses[m]:.3f}±{stds[m]:.3f}"
                if m == best_method:
                    tex_cell = "\\textbf{" + cell + "}"
                    md_cell = f"**{cell}**"
                else:
                    tex_cell = cell
                    md_cell = cell
                cells_tex.append(tex_cell)
                cells_md.append(md_cell)
            else:
                cells_tex.append("—")
                cells_md.append("—")
        tex.append(name + " & " + " & ".join(cells_tex) + r" \\")
        md.append("| " + name + " | " + " | ".join(cells_md) + " |")
    tex.extend([r"\hline", r"\end{tabular}", r"\end{table}"])

    (out_dir / "PUBLICATION_TABLE_3_per_dataset.tex").write_text("\n".join(tex) + "\n")
    (out_dir / "PUBLICATION_TABLE_3_per_dataset.md").write_text("\n".join(md) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results/full_bench_v9")
    args = ap.parse_args()

    inp = Path(args.inp)
    rows = json.loads((inp / "results.json").read_text())
    stats_path = inp / "paired_stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}

    write_table1_ranking(rows, stats, inp)
    write_table2_envtox(rows, stats, inp)
    write_table3_per_dataset(rows, inp)

    print(f"Written publication tables to {inp}:")
    for f in sorted(inp.glob("PUBLICATION_TABLE_*")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
