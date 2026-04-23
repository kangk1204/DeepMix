"""
Integrated benchmark: DeepMixAutoencoder vs. 07_DeepMix baselines.

Strategy:
  1. Use EXACT same data-generation function as 07_DeepMix mixture_benchmark.py
     (LM / LMI / NM / NMI scenarios, same seeds/n/p/rho grid)
  2. Run DeepMixAutoencoder on each condition
  3. Load pre-computed 07_DeepMix results for all other methods
     (ols, qgcomp, wqs, deepmix, elastic_net, tabpfn, super_learner, bkmr, bart, xgboost, rf)
  4. Output unified comparison tables + plots

Usage:
  python scripts/run_integrated_benchmark.py [--n-rep 5] [--output results/integrated]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# Our 09_DeepMixAutoencoder package must be imported FIRST (before 07_DeepMix)
ROOT = Path(__file__).parents[1]
SRC07 = ROOT.parent / "07_DeepMix" / "src"
sys.path.insert(0, str(ROOT))   # 09_DeepMixAutoencoder at front — takes precedence

import torch
from deepmix import DeepMix
from deepmix.training import DeepMixTrainer
from deepmix.utils.reproducibility import seed_everything

# Add 07_DeepMix to path only after our deepmix is already imported
# (used only for reading JSON results, not for importing deepmix modules)


# ---------------------------------------------------------------------------
# Same data-gen function as 07_DeepMix mixture_benchmark._simulate_unified
# ---------------------------------------------------------------------------

def _toeplitz_cov(p: int, rho: float) -> np.ndarray:
    idx = np.arange(int(p), dtype=float)
    return float(rho) ** np.abs(idx[:, None] - idx[None, :])


def simulate_unified(
    *,
    scenario: str,
    n: int,
    p: int,
    k: int = 3,
    rho: float = 0.3,
    noise_sd: float = 1.0,
    test_frac: float = 0.2,
    seed: int = 0,
    counteracting_effects: bool = True,
) -> dict:
    """Exact replica of 07_DeepMix mixture_benchmark._simulate_unified."""
    rng = np.random.default_rng(int(seed))
    cov = _toeplitz_cov(int(p), float(rho))
    z = rng.multivariate_normal(mean=np.zeros(int(p)), cov=cov, size=int(n))
    c = rng.normal(size=(int(n), int(k))) if int(k) > 0 else np.zeros((int(n), 0))
    a_conf = rng.uniform(-0.35, 0.35, size=(int(k), int(p))) if int(k) > 0 else np.zeros((0, int(p)))
    x = z + (c @ a_conf if int(k) > 0 else 0.0)
    x = (x - np.mean(x, axis=0, keepdims=True)) / (np.std(x, axis=0, keepdims=True) + 1e-12)

    s = str(scenario).strip().upper()
    n_active = int(max(1, min(int(p), int(round(max(1.0, float(p) * 0.3))))))
    active_idx = np.sort(rng.choice(np.arange(int(p)), size=n_active, replace=False)).astype(int)
    beta_lin = np.zeros((int(p),))
    beta_quad = np.zeros((int(p),))
    pair_idx: list[tuple[int, int]] = []
    pair_theta: list[float] = []

    if s in {"LM", "LMI"}:
        beta_lin[active_idx] = rng.uniform(0.2, 0.7, size=n_active)
        if counteracting_effects:
            signs = np.ones(n_active)
            signs[::2] = -1.0
            rng.shuffle(signs)
            beta_lin[active_idx] *= signs
    if s in {"NM", "NMI"}:
        beta_lin[active_idx] = rng.uniform(-0.2, 0.5, size=n_active)
        beta_quad[active_idx] = rng.uniform(0.15, 0.45, size=n_active)
    if s in {"LMI", "NMI"}:
        pairs_all = [(int(i), int(j)) for i in active_idx for j in active_idx if int(i) < int(j)]
        n_pairs = int(min(3, len(pairs_all)))
        if n_pairs > 0:
            sel = rng.choice(np.arange(len(pairs_all)), size=n_pairs, replace=False)
            pair_idx = [pairs_all[int(i)] for i in sel]
            pair_theta = [float(v) for v in rng.uniform(0.25, 0.6, size=n_pairs)]

    gamma = rng.uniform(-0.8, 0.8, size=int(k)) if int(k) > 0 else np.zeros(0)

    def _h(xx):
        h = np.asarray(xx, dtype=float) @ beta_lin
        if np.any(beta_quad != 0):
            h = h + (np.asarray(xx, dtype=float) ** 2 - 1.0) @ beta_quad
        for (i, j), t in zip(pair_idx, pair_theta):
            h = h + t * xx[:, i] * xx[:, j]
        return h

    h = _h(x)
    y = h + (c @ gamma if int(k) > 0 else 0.0) + rng.normal(scale=float(noise_sd), size=int(n))

    n_test = max(1, int(round(float(test_frac) * float(n))))
    perm = rng.permutation(int(n))
    te, tr = perm[:n_test], perm[n_test:]

    active_set = set(int(i) for i in active_idx)
    for i, j in pair_idx:
        active_set.add(int(i)); active_set.add(int(j))

    h_te = _h(x[te])
    true_psi = float(np.mean(_h(x[te] + 1.0) - h_te))

    return {
        "train": {"X": x[tr], "C": c[tr], "y": y[tr]},
        "test": {"X": x[te], "C": c[te], "y": y[te]},
        "truth": {
            "active_set": sorted(active_set),
            "beta_linear": beta_lin.tolist(),
            "beta_quadratic": beta_quad.tolist(),
            "true_psi_delta1": true_psi,
        },
    }


# ---------------------------------------------------------------------------
# Run DeepMixAutoencoder on one condition
# ---------------------------------------------------------------------------

def run_dma_one(
    data: dict,
    *,
    epochs: int = 200,
    device: str = "cpu",
    verbose: bool = False,
) -> dict:
    """Run DeepMixAutoencoder and return metrics."""
    train, test = data["train"], data["test"]
    p = train["X"].shape[1]
    q = train["C"].shape[1]
    truth = data["truth"]
    active_set = set(truth["active_set"])

    model = DeepMix(
        p=p, q=q,
        d_embed=16,
        subnet_hidden=32,
        n_heads=2,
        d_out=32,
        interaction_dropout=0.3,
        gate_temperature=0.1,
        gate_init_mean=0.0,
        task="regression",
    )
    trainer = DeepMixTrainer(
        model,
        epochs=epochs,
        lr=1e-3,
        batch_size=min(256, max(16, train["X"].shape[0] // 4)),
        early_stopping_patience=20,
        scheduler_kwargs={
            "lambda_max": 0.10, "beta_init": 0.3, "beta_final": 0.1,
            "warmup_frac": 0.20, "select_frac": 0.60,
            "temp_init": 1.0, "temp_final": 0.05,
        },
        gamma=0.3,
        device=device,
        verbose=verbose,
    )

    t0 = time.time()
    trainer.fit(train["X"], train["y"], train["C"])
    elapsed = time.time() - t0

    model.eval()
    X_te = torch.tensor(test["X"], dtype=torch.float32).to(device)
    C_te = torch.tensor(test["C"], dtype=torch.float32).to(device)
    Y_te = test["y"]

    with torch.no_grad():
        Y_hat, _, _ = model(X_te, C_te)
    Y_pred = Y_hat.cpu().numpy().reshape(-1)

    # Prediction
    mse = float(np.mean((Y_pred - Y_te) ** 2))
    ss_tot = float(np.sum((Y_te - Y_te.mean()) ** 2))
    r2 = float(1.0 - np.sum((Y_te - Y_pred) ** 2) / max(ss_tot, 1e-12))

    # Feature selection
    gates = model.get_gates().cpu().numpy()
    pred_active = set(np.where(gates >= 0.5)[0].tolist())
    inactive = set(range(p)) - active_set
    tp = len(pred_active & active_set)
    fp = len(pred_active & inactive)
    fn = len(active_set - pred_active)
    tn = len(inactive - pred_active)
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision = tp / max(tp + fp, 1)
    fdr = fp / max(tp + fp, 1)

    # Joint effect: psi = E[h(X+1) - h(X)] on test set (model-predicted)
    X_te_shift = X_te + 1.0
    with torch.no_grad():
        Y_hat_shift, _, _ = model(X_te_shift, C_te)
    Y_shift = Y_hat_shift.cpu().numpy().reshape(-1)
    psi_hat = float(np.mean(Y_shift - Y_pred))
    psi_true = truth["true_psi_delta1"]
    bias = psi_hat - psi_true

    return {
        "prediction": {"mse": mse, "r2": r2},
        "selection": {
            "sensitivity": sensitivity,
            "specificity": specificity,
            "precision": precision,
            "fdr": fdr,
            "tp": float(tp), "fp": float(fp), "fn": float(fn), "tn": float(tn),
            "n_selected": float(len(pred_active)),
        },
        "joint_effect": {
            "psi_true": psi_true,
            "psi_hat": psi_hat,
            "bias": bias,
            "squared_error": bias ** 2,
        },
        "computation": {"train_time_sec": elapsed},
        "gates": gates.tolist(),
    }


# ---------------------------------------------------------------------------
# Load 07_DeepMix benchmark results for comparison
# ---------------------------------------------------------------------------

def load_07_results(benchmark_json: Path) -> dict:
    """Load per-run results from 07_DeepMix benchmark JSON."""
    with benchmark_json.open() as f:
        d = json.load(f)
    return d


def summarize_07_by_condition(runs: list[dict]) -> dict:
    """
    Group 07_DeepMix per-run results by (scenario, n, p, rho) and compute means.
    Returns dict[(scenario,n,p,rho)] -> {model: {metric: mean_value}}
    """
    from collections import defaultdict

    grouped: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for run in runs:
        key = (run["scenario"], run["n"], run["p"], run.get("rho", 0.3))
        for model_name, model_data in run["models"].items():
            pred = model_data.get("prediction") or {}
            sel = model_data.get("selection") or {}
            je = model_data.get("joint_effect") or {}
            comp = model_data.get("computation") or {}
            for metric, val in pred.items():
                if val is not None:
                    grouped[key][model_name][f"pred_{metric}"].append(float(val))
            for metric, val in sel.items():
                if val is not None and isinstance(val, (int, float)):
                    grouped[key][model_name][f"sel_{metric}"].append(float(val))
            for metric, val in je.items():
                if val is not None and isinstance(val, (int, float)):
                    grouped[key][model_name][f"je_{metric}"].append(float(val))
            for metric, val in comp.items():
                if val is not None and isinstance(val, (int, float)):
                    grouped[key][model_name][f"comp_{metric}"].append(float(val))

    # Compute means
    summary = {}
    for key, models in grouped.items():
        summary[key] = {}
        for mn, metrics in models.items():
            summary[key][mn] = {k: float(np.mean(v)) for k, v in metrics.items() if v}
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Integrated DeepMixAutoencoder vs 07_DeepMix benchmark")
    parser.add_argument("--benchmark-json",
                        default=str(ROOT.parent / "07_DeepMix" / "reports" /
                                    "full_benchmark_profile" /
                                    "latest_official_full_20260302_bartblend" /
                                    "unified_simulation_benchmark.json"),
                        help="Path to 07_DeepMix benchmark JSON")
    parser.add_argument("--scenarios", default="LM,LMI,NM,NMI")
    parser.add_argument("--n-values", default="250,500",
                        help="Sample sizes to evaluate (subset for speed)")
    parser.add_argument("--p-values", default="10,20")
    parser.add_argument("--rho-values", default="0.3,0.75")
    parser.add_argument("--n-rep", type=int, default=5,
                        help="Number of replicates per condition (07_DeepMix used 20)")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--output", default="results/integrated")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = [s.strip().upper() for s in args.scenarios.split(",")]
    n_vals = [int(x) for x in args.n_values.split(",")]
    p_vals = [int(x) for x in args.p_values.split(",")]
    rho_vals = [float(x) for x in args.rho_values.split(",")]

    # Load 07_DeepMix results
    bm_path = Path(args.benchmark_json)
    print(f"Loading 07_DeepMix results from: {bm_path}")
    if bm_path.exists():
        d07 = load_07_results(bm_path)
        summary_07 = summarize_07_by_condition(d07["per_run"])
        print(f"  Loaded {len(d07['per_run'])} runs, {len(summary_07)} unique conditions")
    else:
        print("  WARNING: 07_DeepMix benchmark JSON not found. Skipping comparison.")
        summary_07 = {}

    # Run DeepMixAutoencoder
    dma_results: list[dict] = []
    total_conditions = len(scenarios) * len(n_vals) * len(p_vals) * len(rho_vals) * args.n_rep
    done = 0

    print(f"\nRunning DeepMixAutoencoder: {total_conditions} total runs "
          f"({len(scenarios)} scenarios × {len(n_vals)} n × {len(p_vals)} p × "
          f"{len(rho_vals)} rho × {args.n_rep} reps)")
    print("="*70)

    for scenario in scenarios:
        for n in n_vals:
            for p in p_vals:
                for rho in rho_vals:
                    rep_results = []
                    for rep in range(args.n_rep):
                        seed_everything(rep * 1000 + hash(f"{scenario}{n}{p}{rho}") % 1000)
                        data = simulate_unified(
                            scenario=scenario, n=n, p=p, rho=rho,
                            seed=rep * 100, counteracting_effects=True,
                        )
                        print(f"  [{done+1:4d}/{total_conditions}] "
                              f"{scenario} n={n:4d} p={p:2d} rho={rho:.2f} rep={rep} ...",
                              end=" ", flush=True)
                        result = run_dma_one(
                            data, epochs=args.epochs, device=args.device, verbose=args.verbose
                        )
                        rep_results.append(result)
                        print(f"mse={result['prediction']['mse']:.3f} "
                              f"sens={result['selection']['sensitivity']:.2f} "
                              f"t={result['computation']['train_time_sec']:.1f}s")
                        done += 1

                    dma_results.append({
                        "scenario": scenario,
                        "n": n, "p": p, "rho": rho,
                        "n_rep": args.n_rep,
                        "deepmix_autoencoder": {
                            "pred_mse": float(np.mean([r["prediction"]["mse"] for r in rep_results])),
                            "pred_r2": float(np.mean([r["prediction"]["r2"] for r in rep_results])),
                            "sel_sensitivity": float(np.mean([r["selection"]["sensitivity"] for r in rep_results])),
                            "sel_specificity": float(np.mean([r["selection"]["specificity"] for r in rep_results])),
                            "sel_precision": float(np.mean([r["selection"]["precision"] for r in rep_results])),
                            "sel_fdr": float(np.mean([r["selection"]["fdr"] for r in rep_results])),
                            "je_bias": float(np.mean([r["joint_effect"]["bias"] for r in rep_results])),
                            "je_se": float(np.mean([r["joint_effect"]["squared_error"] for r in rep_results])),
                            "comp_train_time": float(np.mean([r["computation"]["train_time_sec"] for r in rep_results])),
                        },
                    })

    # Save raw DMA results
    dma_out = out_dir / "dma_results.json"
    with dma_out.open("w") as f:
        json.dump(dma_results, f, indent=2)
    print(f"\nDeepMixAutoencoder results saved: {dma_out}")

    # ---------------------------------------------------------------------------
    # Build unified comparison table
    # ---------------------------------------------------------------------------
    print("\n" + "="*70)
    print("UNIFIED COMPARISON TABLE")
    print("="*70)

    all_models_07 = ["ols", "qgcomp", "wqs", "elastic_net", "xgboost", "rf",
                     "tabpfn", "bkmr", "bart", "super_learner",
                     "deepmix", "deepmix_tabpfn_blend"]
    model_labels = {
        "ols": "OLS",
        "qgcomp": "qgcomp",
        "wqs": "WQS",
        "elastic_net": "ElasticNet",
        "xgboost": "XGBoost",
        "rf": "RandomForest",
        "tabpfn": "TabPFN",
        "bkmr": "BKMR",
        "bart": "BART",
        "super_learner": "SuperLearner",
        "deepmix": "DeepMix(07)",
        "deepmix_tabpfn_blend": "DM+TabPFN",
        "deepmix_autoencoder": "DeepMix-AE (Ours)",
    }

    # Aggregate across all conditions
    rows: list[dict] = []
    for dma_row in dma_results:
        key = (dma_row["scenario"], dma_row["n"], dma_row["p"], dma_row["rho"])
        row = {
            "scenario": dma_row["scenario"],
            "n": dma_row["n"], "p": dma_row["p"], "rho": dma_row["rho"],
        }

        # DeepMixAutoencoder (our new model)
        dm = dma_row["deepmix_autoencoder"]
        row["deepmix_autoencoder"] = dm

        # 07_DeepMix methods (if available)
        if key in summary_07:
            row["methods_07"] = summary_07[key]
        else:
            row["methods_07"] = {}

        rows.append(row)

    # Print summary by scenario
    for sc in scenarios:
        sc_rows = [r for r in rows if r["scenario"] == sc]
        if not sc_rows:
            continue

        print(f"\n{'='*70}")
        print(f"Scenario: {sc}  (avg over n∈{n_vals}, p∈{p_vals}, rho∈{rho_vals})")
        print(f"{'Model':<22} {'MSE':>8} {'R²':>7} {'Sens':>7} {'Spec':>7} {'FDR':>7} {'Time(s)':>8}")
        print("-"*70)

        # Collect per-method metrics
        method_metrics: dict[str, dict[str, list[float]]] = {}

        for r in sc_rows:
            # Our model
            dm = r["deepmix_autoencoder"]
            mn = "deepmix_autoencoder"
            if mn not in method_metrics:
                method_metrics[mn] = {k: [] for k in dm}
            for k, v in dm.items():
                method_metrics[mn][k].append(v)

            # 07 methods
            for m07, m07_data in r["methods_07"].items():
                if m07 not in method_metrics:
                    method_metrics[m07] = {}
                for k, v in m07_data.items():
                    method_metrics[m07].setdefault(k, []).append(v)

        # Print all methods
        display_order = all_models_07 + ["deepmix_autoencoder"]
        for mn in display_order:
            if mn not in method_metrics:
                continue
            met = method_metrics[mn]
            def _m(k):
                vals = met.get(k, [])
                return float(np.mean(vals)) if vals else float("nan")

            mse = _m("pred_mse")
            r2 = _m("pred_r2")
            sens = _m("sel_sensitivity")
            spec = _m("sel_specificity")
            fdr = _m("sel_fdr")
            t = _m("comp_train_time_sec")

            label = model_labels.get(mn, mn)
            marker = " ◄" if mn == "deepmix_autoencoder" else ""
            print(f"{label+marker:<22} {mse:>8.4f} {r2:>7.3f} {sens:>7.3f} {spec:>7.3f} {fdr:>7.3f} {t:>8.2f}")

    # Save full comparison
    out_table = out_dir / "comparison_table.json"
    with out_table.open("w") as f:
        json.dump(rows, f, indent=2, default=str)
    print(f"\nFull comparison saved: {out_table}")

    # ---------------------------------------------------------------------------
    # Generate comparison plots
    # ---------------------------------------------------------------------------
    try:
        _make_comparison_plots(rows, scenarios, out_dir, all_models_07, model_labels)
        print(f"Plots saved to: {out_dir}/")
    except Exception as e:
        print(f"Plot generation error (non-fatal): {e}")


def _make_comparison_plots(rows, scenarios, out_dir, all_models_07, model_labels):
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    n_sc = len(scenarios)
    fig, axes = plt.subplots(n_sc, 3, figsize=(16, 4 * n_sc))
    if n_sc == 1:
        axes = axes[np.newaxis, :]

    metrics_to_plot = [
        ("pred_mse", "MSE (↓ better)", True),
        ("sel_sensitivity", "Sensitivity (↑ better)", False),
        ("sel_fdr", "FDR (↓ better)", True),
    ]

    colors = plt.cm.tab20.colors

    for si, sc in enumerate(scenarios):
        sc_rows = [r for r in rows if r["scenario"] == sc]
        method_mets: dict[str, dict[str, list]] = {}

        for r in sc_rows:
            dm = r["deepmix_autoencoder"]
            mn = "deepmix_autoencoder"
            method_mets.setdefault(mn, {})
            for k, v in dm.items():
                method_mets[mn].setdefault(k, []).append(v)
            for m07, m07d in r["methods_07"].items():
                method_mets.setdefault(m07, {})
                for k, v in m07d.items():
                    method_mets[m07].setdefault(k, []).append(v)

        display = all_models_07 + ["deepmix_autoencoder"]
        display = [m for m in display if m in method_mets]

        for mi, (metric_key, metric_label, lower_better) in enumerate(metrics_to_plot):
            ax = axes[si, mi]
            vals = []
            lbls = []
            clrs = []
            for i, mn in enumerate(display):
                vs = method_mets[mn].get(metric_key, [])
                if vs:
                    vals.append(float(np.mean(vs)))
                    lbls.append(model_labels.get(mn, mn))
                    clrs.append("#e74c3c" if mn == "deepmix_autoencoder" else colors[i % len(colors)])

            if not vals:
                continue

            y_pos = np.arange(len(vals))
            bars = ax.barh(y_pos, vals, color=clrs, edgecolor="white", linewidth=0.3)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(lbls, fontsize=8)
            ax.set_xlabel(metric_label, fontsize=9)
            if mi == 0:
                ax.set_ylabel(f"Scenario: {sc}", fontsize=10, fontweight="bold")
            ax.set_title(metric_label, fontsize=9)
            ax.grid(True, axis="x", alpha=0.3)

            # Star our model
            dma_idx = [i for i, l in enumerate(lbls) if "AE" in l]
            for i in dma_idx:
                ax.get_yticklabels()[i].set_color("#e74c3c")
                ax.get_yticklabels()[i].set_fontweight("bold")

    plt.suptitle("DeepMix-Autoencoder vs Baseline Methods\n(◄ = Ours)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "comparison_all_scenarios.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: comparison_all_scenarios.png")


if __name__ == "__main__":
    main()
