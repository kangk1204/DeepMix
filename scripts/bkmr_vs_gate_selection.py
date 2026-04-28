"""
Head-to-head interpretability benchmark:
DeepMix-ICL gate-frequency PIP vs BKMR (GP-ARD) length-scale PIP vs
classic WQS / qgcomp / Lasso importance.

All compared on ground-truth active feature recovery on synthetic NHANES-like
data where the truth is known.

Metrics per method:
- Precision, Recall, F1 at threshold 0.5
- AUROC (discrimination of active vs inactive features)
- Top-k precision (k = n_active)
- Rank correlation with true |beta|
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, f1_score

os.environ.setdefault("SCIPY_ARRAY_API", "1")

from deepmix.benchmark.baselines import fit_baseline
from deepmix.benchmark.nhanes_like import NhanesLikeConfig, simulate_nhanes_like
from deepmix.api import DeepMixSOTA


def true_binary_active(active_idx: list[int], p: int) -> np.ndarray:
    v = np.zeros(p, dtype=int)
    for i in active_idx:
        v[int(i)] = 1
    return v


def true_importance(beta_linear: list[float], beta_quad: list[float]) -> np.ndarray:
    """Ground-truth importance = |beta_linear| + |beta_quadratic|."""
    return np.abs(np.asarray(beta_linear)) + np.abs(np.asarray(beta_quad))


def eval_method_selection(
    importance: np.ndarray,
    selected: np.ndarray,
    true_binary: np.ndarray,
    true_imp: np.ndarray,
    n_active: int,
) -> dict:
    pred_bin = (selected > 0.5).astype(int)
    metrics: dict = {}

    # Binary classification metrics (selection)
    try:
        auroc = float(roc_auc_score(true_binary, importance))
    except ValueError:
        auroc = float("nan")
    metrics["auroc"] = auroc

    f1 = float(f1_score(true_binary, pred_bin, zero_division=0))
    metrics["f1"] = f1

    tp = int(((pred_bin == 1) & (true_binary == 1)).sum())
    fp = int(((pred_bin == 1) & (true_binary == 0)).sum())
    fn = int(((pred_bin == 0) & (true_binary == 1)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    metrics["precision"] = float(prec)
    metrics["recall"] = float(rec)

    # Top-k precision: of top n_active by importance, how many are truly active
    order = np.argsort(-importance)
    topk = order[:n_active]
    topk_prec = float(true_binary[topk].mean())
    metrics["top_k_precision"] = topk_prec

    # Rank correlation with true importance (using Spearman)
    try:
        rho, _ = stats.spearmanr(importance, true_imp)
        metrics["spearman_rho"] = float(rho)
    except Exception:
        metrics["spearman_rho"] = float("nan")

    return metrics


def run_head_to_head(seeds: list[int], scenarios: list[tuple[str, dict]], device: str) -> list[dict]:
    rows: list[dict] = []
    for seed in seeds:
        for scen_name, scen_cfg in scenarios:
            print(f"\n>>> scenario={scen_name} seed={seed}")
            data = simulate_nhanes_like(NhanesLikeConfig(seed=seed, **scen_cfg))
            tr = data["train"]
            X = tr["X"].astype(np.float32)
            Y = tr["y"].astype(np.float32)
            C = tr["C"].astype(np.float32)
            p = X.shape[1]
            active_idx = data["truth"]["active_idx"]
            true_bin = true_binary_active(active_idx, p)
            true_imp = true_importance(
                data["truth"]["beta_linear"], data["truth"]["beta_quadratic"]
            )
            n_active = int(true_bin.sum())

            # --- DeepMix-ICL ---
            print("  [1/6] DeepMix-ICL", flush=True)
            sota = DeepMixSOTA(
                n_members=5,
                epochs=80,
                device=device,
                backend="tabpfn_hybrid",
                tabpfn_n_members=3,
                tabpfn_subsample="auto",
                trainer_kwargs={"amp": device == "cuda", "early_stopping_patience": 15},
            )
            sota.fit(X, Y, C)
            w = sota.mixture_weights()
            rows.append({
                "scenario": scen_name, "seed": seed, "method": "deepmix_icl",
                **eval_method_selection(
                    importance=w["importance"],
                    selected=w["selected"],
                    true_binary=true_bin, true_imp=true_imp, n_active=n_active,
                ),
            })

            # --- Baselines ---
            for name in ["bkmr", "wqs", "qgcomp", "lasso", "adaptive_lasso", "ers"]:
                print(f"  [next] {name}", flush=True)
                try:
                    r = fit_baseline(name, X, Y, C, device=device)
                    rows.append({
                        "scenario": scen_name, "seed": seed, "method": name,
                        **eval_method_selection(
                            importance=r.importance,
                            selected=r.selected,
                            true_binary=true_bin, true_imp=true_imp, n_active=n_active,
                        ),
                    })
                except Exception as e:
                    print(f"    FAIL: {type(e).__name__}: {e}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/bkmr_vs_gate")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    scenarios = [
        ("easy", dict(n=1500, p=12, q=4, n_active=4, rho_within=0.45, rho_between=0.10)),
        ("hard", dict(n=1500, p=20, q=4, n_active=6, rho_within=0.60, rho_between=0.20)),
        ("highdim", dict(n=600, p=40, q=4, n_active=5, rho_within=0.55, rho_between=0.18)),
        ("sparse", dict(n=1500, p=25, q=4, n_active=3, rho_within=0.55, rho_between=0.15)),
    ]

    rows = run_head_to_head(seeds, scenarios, device=args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(rows, indent=2))

    # Aggregate per-method mean across seeds/scenarios
    from collections import defaultdict
    agg: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for k, v in r.items():
            if k in {"scenario", "seed", "method"}:
                continue
            if isinstance(v, (int, float)) and np.isfinite(v):
                agg[r["method"]][k].append(float(v))

    print("\n=== Aggregate: mean ± std across {} (scenario, seed) combos ===".format(len(seeds) * len(scenarios)))
    print(f"{'Method':<18} {'AUROC':>14} {'F1':>14} {'TopK-Prec':>14} {'Spearman':>14}")
    lines = [f"{'Method':<18} | {'AUROC':>14} | {'F1':>14} | {'TopK-Prec':>14} | {'Spearman':>14} |"]
    lines.append("|" + "-" * 18 + "|" + "-" * 16 + "|" + "-" * 16 + "|" + "-" * 16 + "|" + "-" * 16 + "|")
    # Sort methods by mean AUROC desc
    order = sorted(agg.keys(), key=lambda m: -np.mean(agg[m]["auroc"]))
    for m in order:
        def fmt(key: str) -> str:
            vs = agg[m].get(key, [])
            if not vs:
                return "n/a"
            return f"{np.mean(vs):.3f} ± {np.std(vs):.3f}"

        row = f"{m:<18} {fmt('auroc'):>14} {fmt('f1'):>14} {fmt('top_k_precision'):>14} {fmt('spearman_rho'):>14}"
        print(row)
        lines.append(f"| {m:<16} | {fmt('auroc'):>14} | {fmt('f1'):>14} | {fmt('top_k_precision'):>14} | {fmt('spearman_rho'):>14} |")

    (out / "SUMMARY.md").write_text("# BKMR vs DeepMix-ICL gate selection\n\n" + "\n".join(lines) + "\n")
    print(f"\nSaved: {out / 'results.json'}, {out / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
