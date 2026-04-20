"""
NHANES-like benchmark with DeepMix v3 (FT encoder) + ensemble variant.

Runs against all baselines. Compared to v0 script, this:
  * Uses FTEncoder as default encoder
  * Adds DeepMix-Ensemble (5-seed) as a separate method
  * Higher d_embed, more encoder layers, tighter sparsity schedule
  * AMP + SWA on by default
"""

from __future__ import annotations

import argparse
import copy
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from deepmix.benchmark.baselines import fit_baseline
from deepmix.benchmark.metrics import regression_metrics, selection_metrics
from deepmix.benchmark.nhanes_like import NhanesLikeConfig, simulate_nhanes_like
from deepmix.analysis.selection_utils import (
    DEFAULT_ENSEMBLE_FREQ_THRESHOLD,
    DEFAULT_ENSEMBLE_MEAN_THRESHOLD,
    select_from_ensemble,
)
from deepmix.model.deepmix import DeepMix
from deepmix.training.trainer import DeepMixTrainer, ensemble_gates, ensemble_predict, fit_ensemble
from deepmix.utils.reproducibility import seed_everything

warnings.filterwarnings("ignore", category=UserWarning)

SCENARIO_CONFIGS: dict[str, dict] = {
    "easy": dict(n=1500, p=12, q=4, n_active=4, rho_within=0.45, rho_between=0.1),
    "hard": dict(n=1500, p=20, q=4, n_active=6, rho_within=0.6, rho_between=0.2),
    "highdim": dict(n=600, p=40, q=4, n_active=5, rho_within=0.55, rho_between=0.18),
    "sparse": dict(n=1500, p=25, q=4, n_active=3, rho_within=0.55, rho_between=0.15),
}


def make_deepmix_factory(p: int, q: int, task: str = "regression", **overrides):
    mk = dict(
        p=p,
        q=q,
        d_embed=32,
        subnet_hidden=32,
        subnet_layers=2,
        n_heads=4,
        n_encoder_layers=3,
        d_out=64,
        interaction_dropout=0.2,
        subnet_dropout=0.1,
        gate_temperature=0.1,
        gate_init_mean=0.0,
        task=task,
        encoder="ft",
    )
    mk.update(overrides)

    def _factory():
        return DeepMix(**mk)

    return _factory


def make_trainer_kwargs(n: int, epochs: int, device: str, p: int = 20):
    # Scale sparsity with p so small-p problems get tighter pressure per feature
    lambda_max = max(0.15, 4.0 / max(p, 4))
    return dict(
        epochs=epochs,
        lr=1e-3,
        lr_min=1e-5,
        batch_size=min(256, max(32, n // 8)),
        weight_decay=1e-4,
        grad_clip=1.0,
        early_stopping_patience=30,
        scheduler_kwargs=dict(
            lambda_max=lambda_max,
            beta_init=0.5,
            beta_final=0.1,
            warmup_frac=0.15,
            select_frac=0.65,
            temp_init=1.5,
            temp_final=0.05,
        ),
        gamma=0.8,
        ema_decay=0.995,
        mixup_alpha=0.15,
        lr_warmup_epochs=max(5, int(0.03 * epochs)),
        use_swa=True,
        swa_start_frac=0.85,
        device=device,
        amp=(device == "cuda"),
    )


def run_deepmix_single(data: dict, *, epochs: int = 300, device: str = "cpu", seed: int = 0) -> dict:
    tr = data["train"]
    te = data["test"]
    X, Y, C = tr["X"], tr["y"], tr["C"]
    Xte, Yte, Cte = te["X"], te["y"], te["C"]
    p = X.shape[1]
    q = C.shape[1]
    active = data["truth"]["active_idx"]
    task = "regression" if data["task"] == "regression" else "classification"

    seed_everything(seed)
    model = make_deepmix_factory(p, q, task=task)()
    tk = make_trainer_kwargs(len(Y), epochs, device, p=p)
    tk["verbose"] = False
    tk["seed"] = seed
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
        "name": "deepmix_v3",
        "prediction": reg,
        "selection": sel,
        "compute": {"train_time_sec": elapsed},
        "importance": gates_np.tolist(),
    }


def run_deepmix_ensemble(
    data: dict, *, epochs: int = 300, device: str = "cpu", n_members: int = 5, seed: int = 0
) -> dict:
    tr = data["train"]
    te = data["test"]
    X, Y, C = tr["X"], tr["y"], tr["C"]
    Xte, Yte, Cte = te["X"], te["y"], te["C"]
    p = X.shape[1]
    q = C.shape[1]
    active = data["truth"]["active_idx"]
    task = "regression" if data["task"] == "regression" else "classification"

    factory = make_deepmix_factory(p, q, task=task)
    tk = make_trainer_kwargs(len(Y), epochs, device, p=p)
    tk["verbose"] = False

    t0 = time.time()
    members = fit_ensemble(
        factory,
        X,
        Y,
        C,
        n_members=n_members,
        seeds=[seed * 100 + k for k in range(n_members)],
        trainer_kwargs=tk,
    )
    elapsed = time.time() - t0

    yhat_mean, yhat_std = ensemble_predict(members, Xte, Cte, return_std=True, device=device)
    gates_mat = ensemble_gates(members)  # (M, p)
    gates_mean = gates_mat.mean(axis=0)
    gates_freq = (gates_mat >= 0.5).mean(axis=0)

    # Match the public DeepMixSOTA.mixture_weights() semantics so benchmark
    # selection metrics align with the user-facing API.
    selected = select_from_ensemble(
        gates_mat,
        mean_threshold=DEFAULT_ENSEMBLE_MEAN_THRESHOLD,
        freq_threshold=DEFAULT_ENSEMBLE_FREQ_THRESHOLD,
        strategy="mean_and_freq",
    )

    importance = gates_mean * gates_freq

    reg = regression_metrics(Yte, yhat_mean)
    sel = selection_metrics(active, pred_selected=selected, importance=importance, p=p)

    return {
        "name": "deepmix_ens",
        "prediction": reg,
        "selection": sel,
        "compute": {"train_time_sec": elapsed, "n_members": n_members},
        "importance": gates_mean.tolist(),
        "stability_freq": gates_freq.tolist(),
        "pred_std_mean": float(yhat_std.mean()),
    }


def run_one_baseline(name: str, data: dict, *, device: str = "cpu", extra_kwargs: dict | None = None) -> dict:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", default="easy,hard")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument(
        "--methods",
        default=",".join(
            [
                "ols",
                "lasso",
                "elastic_net",
                "random_forest",
                "xgboost",
                "krr_bkmr",
                "wqs",
                "qgcomp",
                "mlp",
                "ft_transformer",
                "deepmix_v3",
                "deepmix_ens",
            ]
        ),
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-members", type=int, default=5)
    parser.add_argument("--out", default="results/nhanes_like/v3")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    all_rows: list[dict] = []
    total = len(scenarios) * len(seeds) * len(methods)
    done = 0
    print(f"Running {total} evaluations on {args.device}")
    print("=" * 80)

    for scen in scenarios:
        if scen not in SCENARIO_CONFIGS:
            print(f"Skipping unknown scenario {scen}")
            continue
        cfg = SCENARIO_CONFIGS[scen]
        for seed in seeds:
            data = simulate_nhanes_like(NhanesLikeConfig(seed=seed, **cfg))
            for method in methods:
                t0 = time.time()
                try:
                    if method == "deepmix_v3":
                        r = run_deepmix_single(data, epochs=args.epochs, device=args.device, seed=seed)
                    elif method == "deepmix_ens":
                        r = run_deepmix_ensemble(
                            data, epochs=args.epochs, device=args.device, n_members=args.n_members, seed=seed
                        )
                    else:
                        seed_everything(seed)
                        r = run_one_baseline(
                            method,
                            data,
                            device=args.device,
                            extra_kwargs={"epochs": args.epochs} if method in {"mlp", "ft_transformer"} else None,
                        )
                    r["scenario"] = scen
                    r["seed"] = seed
                    all_rows.append(r)
                    done += 1
                    print(
                        f"[{done:3d}/{total}] {scen:>8} seed={seed} {method:<16} "
                        f"RMSE={r['prediction']['rmse']:.3f} R2={r['prediction']['r2']:.3f} "
                        f"F1={r['selection']['f1']:.3f} Spec={r['selection']['specificity']:.3f} "
                        f"AUROC={r['selection']['auroc_selection']:.3f} t={time.time()-t0:.1f}s"
                    )
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f"[{done+1:3d}/{total}] {scen:>8} seed={seed} {method:<16} FAIL: {type(e).__name__}: {e}")
                    done += 1

    out_json = out_dir / "results.json"
    with out_json.open("w") as f:
        json.dump(all_rows, f, indent=2)
    print(f"\nSaved {len(all_rows)} rows to {out_json}")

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
        ordered = sorted(by_method.items(), key=lambda kv: np.mean([r["prediction"]["rmse"] for r in kv[1]]))
        for name, rs in ordered:
            rmse = np.mean([r["prediction"]["rmse"] for r in rs])
            r2 = np.mean([r["prediction"]["r2"] for r in rs])
            f1 = np.mean([r["selection"]["f1"] for r in rs])
            sens = np.mean([r["selection"]["sensitivity"] for r in rs])
            spec = np.mean([r["selection"]["specificity"] for r in rs])
            auroc = np.mean([r["selection"]["auroc_selection"] for r in rs])
            tm = np.mean([r["compute"]["train_time_sec"] for r in rs])
            flag = " <<" if name.startswith("deepmix") else ""
            print(f"{name:<16} {rmse:>7.3f} {r2:>7.3f} {f1:>6.3f} {sens:>6.3f} {spec:>6.3f} {auroc:>6.3f} {tm:>7.1f}{flag}")


if __name__ == "__main__":
    main()
