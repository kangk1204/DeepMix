"""
Full simulation benchmark: runs DeepMix on all 6 scenarios across multiple seeds
and evaluates feature selection accuracy + prediction performance.

Usage:
  python scripts/run_simulation.py [--scenario S1] [--seeds 0,1,2] [--output results/]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))

from deepmix import DeepMix
from deepmix.data import (
    simulate_s1_linear,
    simulate_s2_nonlinear_single,
    simulate_s3_interaction_only,
    simulate_s4_high_dimensional,
    simulate_s5_correlated,
    simulate_s6_binary_outcome,
)
from deepmix.training import DeepMixTrainer
from deepmix.utils.reproducibility import seed_everything


SCENARIO_FNS = {
    "S1": simulate_s1_linear,
    "S2": simulate_s2_nonlinear_single,
    "S3": simulate_s3_interaction_only,
    "S4": simulate_s4_high_dimensional,
    "S5": simulate_s5_correlated,
    "S6": simulate_s6_binary_outcome,
}

SCENARIO_KWARGS = {
    "S4": {"n": 1000, "p": 50},
}


def compute_feature_selection_metrics(
    gates: np.ndarray, true_active: list[int], threshold: float = 0.5
) -> dict[str, float]:
    p = len(gates)
    pred_active = set(np.where(gates >= threshold)[0].tolist())
    true_set = set(true_active)

    tp = len(pred_active & true_set)
    fp = len(pred_active - true_set)
    fn = len(true_set - pred_active)
    tn = p - tp - fp - fn

    tpr = tp / max(len(true_set), 1)
    fpr = fp / max(p - len(true_set), 1)
    precision = tp / max(tp + fp, 1)
    recall = tpr
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    jaccard = tp / max(tp + fp + fn, 1)

    return {
        "tpr": tpr,
        "fpr": fpr,
        "precision": precision,
        "f1": f1,
        "jaccard": jaccard,
        "n_selected": len(pred_active),
    }


def run_single(
    scenario_name: str,
    seed: int,
    epochs: int = 300,
    verbose: bool = False,
) -> dict:
    seed_everything(seed)

    fn = SCENARIO_FNS[scenario_name]
    kw = SCENARIO_KWARGS.get(scenario_name, {})
    task = "classification" if scenario_name == "S6" else "regression"

    data = fn(seed=seed, **kw)
    train = data["train"]
    test = data["test"]
    truth = data["truth"]
    p = train["X"].shape[1]
    q = train["C"].shape[1]

    model = DeepMix(
        p=p,
        q=q,
        d_embed=16,
        subnet_hidden=32,
        n_heads=2,
        d_out=32,
        interaction_dropout=0.3,
        gate_temperature=0.1,
        gate_init_mean=0.0,
        task=task,
    )

    trainer = DeepMixTrainer(
        model,
        epochs=epochs,
        lr=1e-3,
        batch_size=64,
        early_stopping_patience=20,
        scheduler_kwargs={
            "lambda_max": 0.10, "beta_init": 0.3, "beta_final": 0.1,
            "warmup_frac": 0.20, "select_frac": 0.60,
            "temp_init": 1.0, "temp_final": 0.05,
        },
        gamma=0.3,
        verbose=verbose,
    )

    t0 = time.time()
    trainer.fit(train["X"], train["y"], train["C"])
    elapsed = time.time() - t0

    # Evaluate
    import torch
    model.eval()
    X_te = torch.tensor(test["X"], dtype=torch.float32)
    C_te = torch.tensor(test["C"], dtype=torch.float32)
    Y_te = test["y"]

    with torch.no_grad():
        Y_hat, _, _ = model(X_te, C_te)
    Y_pred = Y_hat.numpy().reshape(-1)

    if task == "regression":
        mse = float(np.mean((Y_pred - Y_te) ** 2))
        rmse = float(np.sqrt(mse))
        metrics = {"mse": mse, "rmse": rmse}
    else:
        from sklearn.metrics import roc_auc_score, brier_score_loss
        metrics = {
            "auc": float(roc_auc_score(Y_te, Y_pred)),
            "brier": float(brier_score_loss(Y_te, Y_pred)),
        }

    gates = model.get_gates().numpy()
    true_active = truth.get("active_idx", [])
    fs_metrics = compute_feature_selection_metrics(gates, true_active)

    return {
        "scenario": scenario_name,
        "seed": seed,
        "elapsed_sec": round(elapsed, 2),
        "n_active_truth": len(true_active),
        "gates": gates.tolist(),
        **metrics,
        **fs_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description="DeepMix simulation benchmark")
    parser.add_argument("--scenarios", default="S1,S2,S3,S4,S5,S6",
                        help="Comma-separated scenario names (default: all)")
    parser.add_argument("--seeds", default="0,1,2,3,4",
                        help="Comma-separated seeds (default: 0-4)")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--output", default="results/simulation",
                        help="Output directory for results JSON")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    scenarios = [s.strip().upper() for s in args.scenarios.split(",")]
    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for sc in scenarios:
        if sc not in SCENARIO_FNS:
            print(f"Unknown scenario: {sc}. Available: {list(SCENARIO_FNS)}")
            continue
        for seed in seeds:
            print(f"Running {sc} | seed={seed} ...", end=" ", flush=True)
            try:
                result = run_single(sc, seed, epochs=args.epochs, verbose=args.verbose)
                all_results.append(result)
                print(f"done | rmse={result.get('rmse', result.get('auc', '?')):.4f} "
                      f"| f1={result['f1']:.3f} | elapsed={result['elapsed_sec']}s")
            except Exception as e:
                print(f"FAILED: {e}")

    out_path = out_dir / "results.json"
    with out_path.open("w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    # Print summary table
    print("\n=== SUMMARY ===")
    print(f"{'Scenario':<6} {'Metric':<8} {'F1':<8} {'TPR':<8} {'FPR':<8} {'n_sel':<6}")
    for sc in scenarios:
        sc_results = [r for r in all_results if r["scenario"] == sc]
        if not sc_results:
            continue
        metric_key = "rmse" if "rmse" in sc_results[0] else "auc"
        metric_vals = [r[metric_key] for r in sc_results]
        f1_vals = [r["f1"] for r in sc_results]
        tpr_vals = [r["tpr"] for r in sc_results]
        fpr_vals = [r["fpr"] for r in sc_results]
        n_sel_vals = [r["n_selected"] for r in sc_results]
        print(f"{sc:<6} {np.mean(metric_vals):.4f}   "
              f"{np.mean(f1_vals):.3f}    {np.mean(tpr_vals):.3f}    "
              f"{np.mean(fpr_vals):.3f}    {np.mean(n_sel_vals):.1f}")


if __name__ == "__main__":
    main()
