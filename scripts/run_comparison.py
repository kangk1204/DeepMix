"""
Head-to-head comparison: DeepMix vs ablations (DeepMix-NoRecon, DeepMix-NoGate)
and baseline methods (Elastic Net, XGBoost).

Usage:
  python scripts/run_comparison.py [--scenario S1] [--seeds 0,1,2]
"""

from __future__ import annotations

import argparse
import json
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

SCENARIO_KWARGS = {"S4": {"n": 1000, "p": 50}}


def _mse(y_true, y_pred):
    return float(np.mean((np.array(y_true) - np.array(y_pred)) ** 2))


def run_deepmix_full(train, test, p, q, task, seed, epochs):
    """DeepMix-Full: prediction + reconstruction + gates."""
    seed_everything(seed)
    model = DeepMix(p=p, q=q, hidden_dims=[128, 64, 32], task=task)
    trainer = DeepMixTrainer(
        model, epochs=epochs, lr=1e-3, batch_size=64,
        early_stopping_patience=30,
        scheduler_kwargs={"lambda_max": 5e-3},
        verbose=False,
    )
    trainer.fit(train["X"], train["y"], train["C"])
    return model, trainer


def run_deepmix_norecon(train, test, p, q, task, seed, epochs):
    """DeepMix-NoRecon: supervised-only, no reconstruction head (beta=0)."""
    seed_everything(seed)
    model = DeepMix(p=p, q=q, hidden_dims=[128, 64, 32], task=task)
    trainer = DeepMixTrainer(
        model, epochs=epochs, lr=1e-3, batch_size=64,
        early_stopping_patience=30,
        scheduler_kwargs={"lambda_max": 5e-3, "beta_init": 0.0, "beta_final": 0.0},
        verbose=False,
    )
    trainer.fit(train["X"], train["y"], train["C"])
    return model, trainer


def run_deepmix_nogate(train, test, p, q, task, seed, epochs):
    """DeepMix-NoGate: standard NN without feature gate (lambda=0 throughout)."""
    seed_everything(seed)
    model = DeepMix(p=p, q=q, hidden_dims=[128, 64, 32], task=task)
    trainer = DeepMixTrainer(
        model, epochs=epochs, lr=1e-3, batch_size=64,
        early_stopping_patience=30,
        scheduler_kwargs={"lambda_max": 0.0, "beta_init": 0.5, "beta_final": 0.3},
        verbose=False,
    )
    trainer.fit(train["X"], train["y"], train["C"])
    return model, trainer


def run_elastic_net(train, test, task):
    """Elastic Net baseline."""
    from sklearn.linear_model import ElasticNetCV, LogisticRegressionCV
    from sklearn.metrics import roc_auc_score, brier_score_loss

    X_tr = np.hstack([train["X"], train["C"]]) if train["C"].shape[1] > 0 else train["X"]
    X_te = np.hstack([test["X"], test["C"]]) if test["C"].shape[1] > 0 else test["X"]

    if task == "regression":
        clf = ElasticNetCV(cv=5, l1_ratio=[0.1, 0.5, 0.9, 1.0])
        clf.fit(X_tr, train["y"])
        y_pred = clf.predict(X_te)
        return {"mse": _mse(test["y"], y_pred), "method": "ElasticNet"}
    else:
        clf = LogisticRegressionCV(cv=5, penalty="elasticnet", solver="saga",
                                   l1_ratios=[0.1, 0.5, 0.9])
        clf.fit(X_tr, train["y"])
        y_prob = clf.predict_proba(X_te)[:, 1]
        return {
            "auc": float(roc_auc_score(test["y"], y_prob)),
            "brier": float(brier_score_loss(test["y"], y_prob)),
            "method": "ElasticNet",
        }


def run_xgboost(train, test, task):
    """XGBoost baseline."""
    try:
        import xgboost as xgb
        from sklearn.metrics import roc_auc_score, brier_score_loss
    except ImportError:
        return {"method": "XGBoost", "error": "xgboost not installed"}

    X_tr = np.hstack([train["X"], train["C"]]) if train["C"].shape[1] > 0 else train["X"]
    X_te = np.hstack([test["X"], test["C"]]) if test["C"].shape[1] > 0 else test["X"]

    if task == "regression":
        clf = xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05,
                                verbosity=0, random_state=42)
        clf.fit(X_tr, train["y"])
        y_pred = clf.predict(X_te)
        return {"mse": _mse(test["y"], y_pred), "method": "XGBoost"}
    else:
        clf = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                                 verbosity=0, use_label_encoder=False,
                                 eval_metric="logloss", random_state=42)
        clf.fit(X_tr, train["y"])
        y_prob = clf.predict_proba(X_te)[:, 1]
        return {
            "auc": float(roc_auc_score(test["y"], y_prob)),
            "brier": float(brier_score_loss(test["y"], y_prob)),
            "method": "XGBoost",
        }


def eval_deepmix(model, test, task):
    import torch
    model.eval()
    X_te = torch.tensor(test["X"], dtype=torch.float32)
    C_te = torch.tensor(test["C"], dtype=torch.float32)
    with torch.no_grad():
        Y_hat, _, _ = model(X_te, C_te)
    y_pred = Y_hat.numpy().reshape(-1)

    if task == "regression":
        return {"mse": _mse(test["y"], y_pred)}
    else:
        from sklearn.metrics import roc_auc_score, brier_score_loss
        return {
            "auc": float(roc_auc_score(test["y"], y_pred)),
            "brier": float(brier_score_loss(test["y"], y_pred)),
        }


def run_one(scenario_name, seed, epochs):
    fn = SCENARIO_FNS[scenario_name]
    kw = SCENARIO_KWARGS.get(scenario_name, {})
    task = "classification" if scenario_name == "S6" else "regression"

    data = fn(seed=seed, **kw)
    train, test = data["train"], data["test"]
    p, q = train["X"].shape[1], train["C"].shape[1]
    true_active = data["truth"].get("active_idx", [])

    results = {"scenario": scenario_name, "seed": seed}

    # DeepMix variants
    for variant_name, fn_variant in [
        ("DeepMix-Full", run_deepmix_full),
        ("DeepMix-NoRecon", run_deepmix_norecon),
        ("DeepMix-NoGate", run_deepmix_nogate),
    ]:
        print(f"  {variant_name}...", end=" ", flush=True)
        try:
            model, trainer = fn_variant(train, test, p, q, task, seed, epochs)
            m = eval_deepmix(model, test, task)
            gates = model.get_gates().numpy()
            pred_active = set(np.where(gates >= 0.5)[0].tolist())
            true_set = set(true_active)
            tp = len(pred_active & true_set)
            f1 = (2 * tp / max(2 * tp + len(pred_active - true_set) + len(true_set - pred_active), 1))
            m["f1"] = float(f1)
            m["n_selected"] = len(pred_active)
            results[variant_name] = m
            print("done")
        except Exception as e:
            results[variant_name] = {"error": str(e)}
            print(f"ERROR: {e}")

    # Baselines
    for method_name, fn_method in [
        ("ElasticNet", lambda: run_elastic_net(train, test, task)),
        ("XGBoost", lambda: run_xgboost(train, test, task)),
    ]:
        print(f"  {method_name}...", end=" ", flush=True)
        try:
            m = fn_method()
            results[method_name] = m
            print("done")
        except Exception as e:
            results[method_name] = {"error": str(e)}
            print(f"ERROR: {e}")

    return results


def main():
    parser = argparse.ArgumentParser(description="DeepMix comparison benchmark")
    parser.add_argument("--scenarios", default="S1,S2,S3,S5")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--output", default="results/comparison")
    args = parser.parse_args()

    scenarios = [s.strip().upper() for s in args.scenarios.split(",")]
    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for sc in scenarios:
        for seed in seeds:
            print(f"\n{'='*50}")
            print(f"Scenario={sc} | seed={seed}")
            result = run_one(sc, seed, args.epochs)
            all_results.append(result)

    out_path = out_dir / "comparison_results.json"
    with out_path.open("w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
