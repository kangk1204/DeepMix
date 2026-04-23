"""
NHANES-like benchmark runner.

Compares DeepMix against all registered baselines on synthetic NHANES-like
data across multiple scenarios and seeds, saving metric summaries to JSON.

Usage:
  python scripts/run_nhanes_like_benchmark.py \
      --scenarios easy,hard,highdim,sparse \
      --seeds 0,1,2,3,4 \
      --device cuda \
      --out results/nhanes_like/v0
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np

from deepmix.benchmark.baselines import BASELINE_REGISTRY, fit_baseline
from deepmix.benchmark.metrics import regression_metrics, selection_metrics
from deepmix.benchmark.nhanes_like import NhanesLikeConfig, simulate_nhanes_like
from deepmix.model.deepmix import DeepMix
from deepmix.training.trainer import DeepMixTrainer
from deepmix.utils.reproducibility import seed_everything

warnings.filterwarnings("ignore", category=UserWarning)

SCENARIO_CONFIGS: dict[str, dict] = {
    # Small-p, moderately correlated, moderate sparsity
    "easy": dict(n=1500, p=12, q=4, n_active=4, rho_within=0.45, rho_between=0.1),
    # Realistic NHANES-scale mixture
    "hard": dict(n=1500, p=20, q=4, n_active=6, rho_within=0.6, rho_between=0.2),
    # High-dim, small n
    "highdim": dict(n=600, p=40, q=4, n_active=5, rho_within=0.55, rho_between=0.18),
    # Very sparse signal
    "sparse": dict(n=1500, p=25, q=4, n_active=3, rho_within=0.55, rho_between=0.15),
}


def run_deepmix(
    data: dict,
    *,
    epochs: int = 300,
    device: str = "cpu",
    verbose: bool = False,
    scheduler_kwargs: dict | None = None,
    trainer_kwargs: dict | None = None,
    model_kwargs: dict | None = None,
) -> dict:
    import torch

    tr = data["train"]
    te = data["test"]
    X, Y, C = tr["X"], tr["y"], tr["C"]
    Xte, Yte, Cte = te["X"], te["y"], te["C"]
    p = X.shape[1]
    q = C.shape[1]
    active = data["truth"]["active_idx"]

    mk = dict(
        p=p,
        q=q,
        d_embed=16,
        subnet_hidden=32,
        n_heads=2,
        d_out=32,
        interaction_dropout=0.3,
        gate_temperature=0.1,
        gate_init_mean=0.0,
        task="regression" if data["task"] == "regression" else "classification",
    )
    if model_kwargs:
        mk.update(model_kwargs)
    model = DeepMix(**mk)

    sk = dict(
        lambda_max=0.15,
        beta_init=0.5,
        beta_final=0.1,
        warmup_frac=0.2,
        select_frac=0.6,
        temp_init=1.0,
        temp_final=0.05,
    )
    if scheduler_kwargs:
        sk.update(scheduler_kwargs)

    tk = dict(
        epochs=epochs,
        lr=1e-3,
        batch_size=min(256, max(16, len(Y) // 4)),
        early_stopping_patience=30,
        scheduler_kwargs=sk,
        gamma=0.3,
        device=device,
        verbose=verbose,
    )
    if trainer_kwargs:
        tk.update(trainer_kwargs)
    trainer = DeepMixTrainer(model, **tk)

    t0 = time.time()
    trainer.fit(X, Y, C)
    elapsed = time.time() - t0

    model.eval()
    with torch.no_grad():
        yhat, _, gates = model(
            torch.tensor(Xte, dtype=torch.float32, device=device),
            torch.tensor(Cte, dtype=torch.float32, device=device),
        )
    yhat = yhat.cpu().numpy().reshape(-1)
    gates_np = gates.cpu().numpy().reshape(-1)

    reg = regression_metrics(Yte, yhat)
    sel = selection_metrics(active, pred_selected=(gates_np >= 0.5).astype(float), importance=gates_np, p=p)

    return {
        "name": "deepmix",
        "prediction": reg,
        "selection": sel,
        "compute": {"train_time_sec": elapsed},
        "importance": gates_np.tolist(),
    }


def run_one_baseline(
    name: str,
    data: dict,
    *,
    device: str = "cpu",
    extra_kwargs: dict | None = None,
) -> dict:
    tr = data["train"]
    te = data["test"]
    X, Y, C = tr["X"], tr["y"], tr["C"]
    Xte, Yte, Cte = te["X"], te["y"], te["C"]
    active = data["truth"]["active_idx"]
    p = X.shape[1]

    kw = {"device": device}
    if extra_kwargs:
        kw.update(extra_kwargs)

    t0 = time.time()
    result = fit_baseline(name, X, Y, C, **kw)
    elapsed = time.time() - t0

    yhat = result.predict_fn(Xte, Cte)
    reg = regression_metrics(Yte, yhat)
    sel = selection_metrics(active, pred_selected=result.selected, importance=result.importance, p=p)

    return {
        "name": name,
        "prediction": reg,
        "selection": sel,
        "compute": {"train_time_sec": elapsed},
        "importance": result.importance.tolist(),
    }


def aggregate(results: list[dict], key: str, sub: str) -> float:
    xs = [r[key][sub] for r in results if key in r and sub in r[key]]
    return float(np.nanmean(xs)) if xs else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", default="easy,hard,highdim,sparse")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--methods", default="ols,lasso,elastic_net,random_forest,xgboost,krr_bkmr,wqs,qgcomp,mlp,ft_transformer,deepmix")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="results/nhanes_like/v0")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    all_rows: list[dict] = []
    total = len(scenarios) * len(seeds) * len(methods)
    done = 0
    print(f"Running {total} evaluations on device={args.device}")
    print("=" * 80)

    for scen in scenarios:
        if scen not in SCENARIO_CONFIGS:
            print(f"Skipping unknown scenario {scen}")
            continue
        cfg_base = SCENARIO_CONFIGS[scen]
        for seed in seeds:
            data = simulate_nhanes_like(NhanesLikeConfig(seed=seed, **cfg_base))
            for method in methods:
                t0 = time.time()
                try:
                    if method == "deepmix":
                        seed_everything(seed)
                        r = run_deepmix(data, epochs=args.epochs, device=args.device, verbose=args.verbose)
                    else:
                        seed_everything(seed)
                        r = run_one_baseline(method, data, device=args.device, extra_kwargs={"epochs": args.epochs} if method in {"mlp", "ft_transformer"} else None)
                    r["scenario"] = scen
                    r["seed"] = seed
                    all_rows.append(r)
                    done += 1
                    print(f"[{done:3d}/{total}] {scen:>8} seed={seed} {method:<16} "
                          f"RMSE={r['prediction']['rmse']:.3f} R2={r['prediction']['r2']:.3f} "
                          f"F1={r['selection']['f1']:.3f} AUROC={r['selection']['auroc_selection']:.3f} "
                          f"t={time.time()-t0:.1f}s")
                except Exception as e:
                    print(f"[{done+1:3d}/{total}] {scen:>8} seed={seed} {method:<16} FAIL: {type(e).__name__}: {str(e)[:100]}")
                    done += 1

    # Save
    out_json = out_dir / "results.json"
    with out_json.open("w") as f:
        json.dump(all_rows, f, indent=2)
    print(f"\nSaved {len(all_rows)} rows to {out_json}")

    # Summary table
    print("\n" + "=" * 80)
    print("SUMMARY (mean across seeds)")
    print("=" * 80)
    for scen in scenarios:
        scen_rows = [r for r in all_rows if r["scenario"] == scen]
        if not scen_rows:
            continue
        print(f"\n--- {scen} ---")
        print(f"{'Method':<16} {'RMSE':>7} {'R²':>7} {'F1':>6} {'Sens':>6} {'Spec':>6} {'AUROC':>6} {'Time':>7}")
        by_method: dict[str, list[dict]] = {}
        for r in scen_rows:
            by_method.setdefault(r["name"], []).append(r)
        # Rank methods by RMSE
        ordered = sorted(by_method.items(), key=lambda kv: np.mean([r["prediction"]["rmse"] for r in kv[1]]))
        for name, rs in ordered:
            rmse = np.mean([r["prediction"]["rmse"] for r in rs])
            r2 = np.mean([r["prediction"]["r2"] for r in rs])
            f1 = np.mean([r["selection"]["f1"] for r in rs])
            sens = np.mean([r["selection"]["sensitivity"] for r in rs])
            spec = np.mean([r["selection"]["specificity"] for r in rs])
            auroc = np.mean([r["selection"]["auroc_selection"] for r in rs])
            tm = np.mean([r["compute"]["train_time_sec"] for r in rs])
            flag = " <<" if name == "deepmix" else ""
            print(f"{name:<16} {rmse:>7.3f} {r2:>7.3f} {f1:>6.3f} {sens:>6.3f} {spec:>6.3f} {auroc:>6.3f} {tm:>7.1f}{flag}")

    # Save summary
    summary_path = out_dir / "summary.txt"
    print(f"\nRaw results: {out_json}")


if __name__ == "__main__":
    main()
