"""
Full benchmark: DeepMix v3 vs 19 baselines across
  * 4 NHANES-like scenarios (easy / hard / highdim / sparse)
  * 3 real tabular datasets (california_housing, diabetes, wine_quality_red, abalone)
  * Real NHANES with 5 metals (BMI / cholesterol / HbA1c outcomes)

Baselines include the full environmental-toxicology SOTA set:
WQS, qgcomp, BKMR (GP), KRR, DML, Group Lasso, Super Learner, GAM, BART,
plus general-purpose tabular SOTA (TabPFN, CatBoost, LightGBM, XGBoost,
FT-Transformer, MLP) and linear baselines.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from deepmix.analysis.selection_utils import (
    DEFAULT_ENSEMBLE_FREQ_THRESHOLD,
    DEFAULT_ENSEMBLE_MEAN_THRESHOLD,
    select_from_ensemble,
)
from deepmix.benchmark.baselines import fit_baseline
from deepmix.benchmark.metrics import regression_metrics, selection_metrics

# Opt-in canonical R bridges (silently skipped if rpy2 or R packages missing).
try:
    from deepmix.benchmark.r_bridge import register_r_baselines
    register_r_baselines()
except Exception as _r_bridge_err:
    print(f"  [R bridge] not available: {_r_bridge_err}")
from deepmix.benchmark.nhanes_like import NhanesLikeConfig, simulate_nhanes_like
from deepmix.benchmark.tabular_datasets import DATASET_REGISTRY, prepare_splits
from deepmix.data.nhanes import load_nhanes
from deepmix.model.deepmix import DeepMix
from deepmix.training.trainer import DeepMixTrainer, ensemble_gates, ensemble_predict, fit_ensemble
from deepmix.utils.reproducibility import seed_everything

warnings.filterwarnings("ignore")

SCENARIO_CONFIGS = {
    "easy":         dict(n=1500, p=12, q=4, n_active=4, rho_within=0.45, rho_between=0.10),
    "hard":         dict(n=1500, p=20, q=4, n_active=6, rho_within=0.60, rho_between=0.20),
    "highdim":      dict(n=600,  p=40, q=4, n_active=5, rho_within=0.55, rho_between=0.18),
    "sparse":       dict(n=1500, p=25, q=4, n_active=3, rho_within=0.55, rho_between=0.15),
    # Stress scenarios for SOTA claim
    "very_highdim": dict(n=800,  p=80, q=4, n_active=6, rho_within=0.50, rho_between=0.15),
    "small_n":      dict(n=300,  p=15, q=4, n_active=4, rho_within=0.55, rho_between=0.15),
    "noisy":        dict(n=1500, p=20, q=4, n_active=5, rho_within=0.55, rho_between=0.15, noise_sd=2.0),
}

DEFAULT_METHODS = [
    # Linear / sparse
    "ols", "lasso", "elastic_net", "adaptive_lasso", "group_lasso", "sparse_group_lasso",
    # Dimension reduction + regression
    "pls", "pcr", "ers",
    # Trees
    "decision_tree", "random_forest", "xgboost", "catboost", "lightgbm", "bart",
    # Kernel / GP
    "svr", "krr_bkmr", "bkmr",
    # Environmental mixture specific (Python approximations)
    "wqs", "qgcomp",
    # Canonical R bridges (require rpy2 + R packages bkmr/qgcomp/gWQS installed)
    "bkmr_r", "qgcomp_r", "wqs_r",
    # Causal / semi-parametric
    "dml", "super_learner", "gam",
    # Deep tabular
    "mlp", "ft_transformer", "tabpfn",
    # DeepMix family
    "deepmix_v3", "deepmix_ens", "deepmix_icl",
]

# Global: prior checkpoint path for deepmix_v4 (override via env or CLI)
PRIOR_CHECKPOINT = "checkpoints/deepmix_prior_v4.pt"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def result_key(row: dict) -> tuple[str, str, int, str]:
    return (
        str(row["suite"]),
        str(row["dataset"]),
        int(row["seed"]),
        str(row["name"]),
    )


def deduplicate_rows(rows: list[dict]) -> list[dict]:
    """Keep the first completed row for each benchmark cell."""
    seen: set[tuple[str, str, int, str]] = set()
    deduped: list[dict] = []
    for row in rows:
        key = result_key(row)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return deduped


def load_existing_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = json.loads(path.read_text())
    if not isinstance(rows, list):
        raise ValueError(f"{path} must contain a JSON list")
    return deduplicate_rows(rows)


def write_results_atomic(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(rows, indent=2))
    tmp.replace(path)


def append_failure(path: Path, failure: dict) -> None:
    with path.open("a") as fh:
        fh.write(json.dumps(failure) + "\n")


def write_metadata(
    path: Path,
    *,
    args: argparse.Namespace,
    started_at: str,
    finished_at: str | None,
    total_evaluations: int,
    processed_evaluations: int,
    successful_rows: int,
    failed_evaluations: int,
    skipped_existing: int,
) -> None:
    payload = {
        "started_at": started_at,
        "updated_at": utc_now_iso(),
        "finished_at": finished_at,
        "args": vars(args),
        "total_evaluations": total_evaluations,
        "processed_evaluations": processed_evaluations,
        "successful_rows": successful_rows,
        "failed_evaluations": failed_evaluations,
        "skipped_existing": skipped_existing,
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def make_factory(p, q, task, **overrides):
    mk = dict(
        p=p, q=q, d_embed=32, subnet_hidden=32, subnet_layers=2,
        n_heads=4, n_encoder_layers=3, d_out=64,
        interaction_dropout=0.2, subnet_dropout=0.1,
        gate_temperature=0.1, gate_init_mean=0.0, encoder="ft", task=task,
    )
    mk.update(overrides)
    return lambda: DeepMix(**mk)


def make_tk(n, epochs, device, p):
    return dict(
        epochs=epochs, lr=1e-3, lr_min=1e-5,
        batch_size=min(256, max(32, n // 8)),
        weight_decay=1e-4, grad_clip=1.0,
        early_stopping_patience=30,
        scheduler_kwargs=dict(
            lambda_max=max(0.15, 4.0 / max(p, 4)),
            beta_init=0.5, beta_final=0.1,
            warmup_frac=0.15, select_frac=0.65,
            temp_init=1.5, temp_final=0.05,
        ),
        gamma=0.8, ema_decay=0.995, mixup_alpha=0.15,
        lr_warmup_epochs=max(5, int(0.03 * epochs)),
        use_swa=True, swa_start_frac=0.85,
        device=device, amp=(device == "cuda"), verbose=False,
    )


def run_deepmix_single(data, *, epochs, device, seed):
    tr, te = data["train"], data["test"]
    active = data["truth"].get("active_idx", None) if "truth" in data else None
    p, q = tr["X"].shape[1], tr["C"].shape[1]
    task = data.get("task", "regression")

    seed_everything(seed)
    model = make_factory(p, q, task)()
    tk = make_tk(len(tr["y"]), epochs, device, p)
    tk["seed"] = seed
    trainer = DeepMixTrainer(model, **tk)

    t0 = time.time()
    sw = tr.get("sample_weights")
    trainer.fit(
        tr["X"].astype(np.float32),
        tr["y"].astype(np.float32),
        tr["C"].astype(np.float32),
        sw.astype(np.float32) if sw is not None else None,
    )
    elapsed = time.time() - t0

    model.eval()
    with torch.no_grad():
        yhat, _, gates = model(
            torch.tensor(te["X"], dtype=torch.float32, device=device),
            torch.tensor(te["C"], dtype=torch.float32, device=device),
        )
    yhat = yhat.cpu().numpy().reshape(-1)
    gates_np = gates.cpu().numpy().reshape(-1)
    reg = regression_metrics(te["y"], yhat)
    if active is not None:
        sel = selection_metrics(active, pred_selected=(gates_np >= 0.5).astype(float), importance=gates_np, p=p)
    else:
        sel = {"f1": float("nan"), "auroc_selection": float("nan"), "sensitivity": float("nan"), "specificity": float("nan")}
    return {
        "name": "deepmix_v3",
        "prediction": reg, "selection": sel,
        "compute": {"train_time_sec": elapsed},
    }


def run_deepmix_ens(data, *, epochs, device, n_members, seed):
    tr, te = data["train"], data["test"]
    active = data["truth"].get("active_idx", None) if "truth" in data else None
    p, q = tr["X"].shape[1], tr["C"].shape[1]
    task = data.get("task", "regression")

    factory = make_factory(p, q, task)
    tk = make_tk(len(tr["y"]), epochs, device, p)

    t0 = time.time()
    sw = tr.get("sample_weights")
    members = fit_ensemble(
        factory,
        tr["X"].astype(np.float32), tr["y"].astype(np.float32), tr["C"].astype(np.float32),
        sample_weights=sw.astype(np.float32) if sw is not None else None,
        n_members=n_members, seeds=[seed * 100 + k for k in range(n_members)],
        trainer_kwargs=tk,
    )
    elapsed = time.time() - t0

    yhat_mean, yhat_std = ensemble_predict(members, te["X"], te["C"], return_std=True, device=device)
    gates_mat = ensemble_gates(members)
    gates_mean = gates_mat.mean(axis=0)
    gates_freq = (gates_mat >= 0.5).mean(axis=0)
    selected = select_from_ensemble(
        gates_mat,
        mean_threshold=DEFAULT_ENSEMBLE_MEAN_THRESHOLD,
        freq_threshold=DEFAULT_ENSEMBLE_FREQ_THRESHOLD,
        strategy="mean_and_freq",
    )
    importance = gates_mean * gates_freq
    reg = regression_metrics(te["y"], yhat_mean)
    if active is not None:
        sel = selection_metrics(active, pred_selected=selected, importance=importance, p=p)
    else:
        sel = {"f1": float("nan"), "auroc_selection": float("nan"), "sensitivity": float("nan"), "specificity": float("nan")}
    return {
        "name": "deepmix_ens",
        "prediction": reg, "selection": sel,
        "compute": {"train_time_sec": elapsed, "n_members": n_members},
    }


def run_baseline(name, data, device, tabpfn_subsample="auto"):
    tr, te = data["train"], data["test"]
    active = data["truth"].get("active_idx", None) if "truth" in data else None
    p = tr["X"].shape[1]
    t0 = time.time()
    r = fit_baseline(
        name,
        tr["X"],
        tr["y"],
        tr["C"],
        device=device,
        tabpfn_subsample=tabpfn_subsample,
    )
    elapsed = time.time() - t0
    yhat = r.predict_fn(te["X"], te["C"])
    reg = regression_metrics(te["y"], yhat)
    if active is not None:
        sel = selection_metrics(active, pred_selected=r.selected, importance=r.importance, p=p)
    else:
        sel = {"f1": float("nan"), "auroc_selection": float("nan"), "sensitivity": float("nan"), "specificity": float("nan")}
    out = {"name": name, "prediction": reg, "selection": sel, "compute": {"train_time_sec": elapsed}}
    if getattr(r, "metadata", None):
        out["metadata"] = r.metadata
    return out


def run_deepmix_v4(data, *, epochs, device, n_members, seed):
    """Prior-fitted DeepMix ensemble (v4) via DeepMixSOTA + prior checkpoint."""
    from deepmix.api import DeepMixSOTA

    tr, te = data["train"], data["test"]
    active = data["truth"].get("active_idx", None) if "truth" in data else None
    p = tr["X"].shape[1]
    task = data.get("task", "regression")

    seed_everything(seed)
    # Tighter epoch budget since prior warm-starts convergence
    v4_epochs = max(80, epochs // 2)
    sota = DeepMixSOTA(
        n_members=n_members,
        epochs=v4_epochs,
        device=device,
        task=task,
        prior_checkpoint=PRIOR_CHECKPOINT,
        trainer_kwargs=dict(
            early_stopping_patience=15,
            amp=(device == "cuda"),
        ),
    )

    t0 = time.time()
    sw = tr.get("sample_weights")
    sota.fit(
        tr["X"].astype(np.float32), tr["y"].astype(np.float32), tr["C"].astype(np.float32),
        sample_weights=sw.astype(np.float32) if sw is not None else None,
    )
    elapsed = time.time() - t0

    y_pred = sota.predict(te["X"], te["C"])
    w = sota.mixture_weights()
    reg = regression_metrics(te["y"], y_pred)
    if active is not None:
        sel = selection_metrics(
            active,
            pred_selected=w["selected"],
            importance=w["importance"],
            p=p,
        )
    else:
        sel = {"f1": float("nan"), "auroc_selection": float("nan"),
               "sensitivity": float("nan"), "specificity": float("nan")}
    return {
        "name": "deepmix_v4",
        "prediction": reg,
        "selection": sel,
        "compute": {"train_time_sec": elapsed, "n_members": n_members},
    }


def run_deepmix_icl(data, *, epochs, device, n_members, seed, tabpfn_subsample="auto"):
    """DeepMix-ICL: TabPFN predictor + DeepMix interpretability head."""
    from deepmix.api import DeepMixSOTA

    tr, te = data["train"], data["test"]
    active = data["truth"].get("active_idx", None) if "truth" in data else None
    p = tr["X"].shape[1]
    task = data.get("task", "regression")

    seed_everything(seed)
    # Short DeepMix training for interpretation; TabPFN needs no training.
    icl_epochs = max(60, epochs // 3)
    sota = DeepMixSOTA(
        n_members=n_members,
        epochs=icl_epochs,
        device=device,
        task=task,
        backend="tabpfn_hybrid",
        tabpfn_n_members=3,
        tabpfn_subsample=tabpfn_subsample,
        trainer_kwargs=dict(
            early_stopping_patience=15,
            amp=(device == "cuda"),
        ),
    )

    t0 = time.time()
    sw = tr.get("sample_weights")
    sota.fit(
        tr["X"].astype(np.float32), tr["y"].astype(np.float32), tr["C"].astype(np.float32),
        sample_weights=sw.astype(np.float32) if sw is not None else None,
    )
    elapsed = time.time() - t0

    y_pred = sota.predict(te["X"], te["C"])
    w = sota.mixture_weights()
    reg = regression_metrics(te["y"], y_pred)
    if active is not None:
        sel = selection_metrics(
            active,
            pred_selected=w["selected"],
            importance=w["importance"],
            p=p,
        )
    else:
        sel = {"f1": float("nan"), "auroc_selection": float("nan"),
               "sensitivity": float("nan"), "specificity": float("nan")}
    return {
        "name": "deepmix_icl",
        "prediction": reg,
        "selection": sel,
        "compute": {"train_time_sec": elapsed, "n_members": n_members},
        "metadata": {"tabpfn": dict(getattr(sota, "_tabpfn_metadata", {}))},
    }


def eval_method(method, data, *, epochs, device, n_members, seed, tabpfn_subsample="auto"):
    if method == "deepmix_v3":
        return run_deepmix_single(data, epochs=epochs, device=device, seed=seed)
    if method == "deepmix_ens":
        return run_deepmix_ens(data, epochs=epochs, device=device, n_members=n_members, seed=seed)
    if method == "deepmix_v4":
        return run_deepmix_v4(data, epochs=epochs, device=device, n_members=n_members, seed=seed)
    if method == "deepmix_icl":
        return run_deepmix_icl(
            data,
            epochs=epochs,
            device=device,
            n_members=n_members,
            seed=seed,
            tabpfn_subsample=tabpfn_subsample,
        )
    seed_everything(seed)
    return run_baseline(method, data, device=device, tabpfn_subsample=tabpfn_subsample)


def build_tabular_data(name, seed):
    d = DATASET_REGISTRY[name]()
    s = prepare_splits(d, seed=seed)
    s["task"] = "regression"
    s["truth"] = {}
    return s


def build_nhanes_real(outcome, seed):
    """Load NHANES real data with train-only standardization AND survey weights.

    NHANES examination weights (WTMEC2YR) reflect complex survey design (over-
    sampling of certain demographics). Dropping them biases the population
    estimand. We forward-propagate them as ``sample_weights`` so methods that
    accept weights (DeepMixSOTA, WQS, qgcomp) can use them.
    """
    data = load_nhanes(outcome=outcome, standardize=False)
    X = data["X"].astype(np.float32)
    Y = data["Y"].astype(np.float32)
    C = data["C"].astype(np.float32)
    W = data.get("W")
    W = np.asarray(W, dtype=np.float32) if W is not None else None

    n = len(Y)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_te = int(0.2 * n)
    te_idx = perm[:n_te]
    tr_idx = perm[n_te:]

    X_tr, X_te = X[tr_idx], X[te_idx]
    C_tr, C_te = C[tr_idx], C[te_idx]
    W_tr = W[tr_idx] if W is not None else None
    W_te = W[te_idx] if W is not None else None

    # Refit standardization on TRAIN only (no test-set leakage).
    def _std_train_only(tr, te):
        mu = tr.mean(axis=0, keepdims=True)
        sd = tr.std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-12, 1.0, sd)
        return (tr - mu) / sd, (te - mu) / sd

    X_tr, X_te = _std_train_only(X_tr, X_te)
    if C_tr.shape[1] > 0:
        C_tr, C_te = _std_train_only(C_tr, C_te)

    tr_block = {"X": X_tr, "y": Y[tr_idx], "C": C_tr}
    te_block = {"X": X_te, "y": Y[te_idx], "C": C_te}
    if W_tr is not None:
        # Normalize weights to mean 1 so they don't scale the loss magnitude.
        w_norm = W_tr / max(W_tr.mean(), 1e-9)
        tr_block["sample_weights"] = w_norm.astype(np.float32)
        te_block["sample_weights"] = (W_te / max(W_te.mean(), 1e-9)).astype(np.float32)

    return {
        "train": tr_block, "test": te_block,
        "names": data["names"], "name": f"nhanes_{outcome}",
        "p": X.shape[1], "q": C.shape[1], "task": "regression", "truth": {},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="nhanes_like,tabular,nhanes_real",
                   help="Comma list of: nhanes_like, tabular, nhanes_real")
    p.add_argument("--scenarios", default="easy,hard,highdim,sparse")
    p.add_argument("--tabular_datasets", default="california_housing,diabetes,wine_quality_red,abalone")
    p.add_argument("--nhanes_outcomes", default="bmi,cholesterol,hba1c")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--n-members", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--tabpfn-subsample",
        default="auto",
        help=(
            "TabPFN context cap for bare TabPFN and DeepMix-ICL. Use 'auto' "
            "for the installed-version cap, a positive integer for an explicit "
            "cap, or 0 for all rows."
        ),
    )
    p.add_argument("--out", default="results/full_bench")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Load existing results.json and skip completed suite/dataset/seed/method cells.",
    )
    p.add_argument(
        "--checkpoint-every",
        type=int,
        default=1,
        help="Write results.json after this many processed evaluations; <=0 writes only at end.",
    )
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"
    failure_path = out_dir / "failures.jsonl"
    metadata_path = out_dir / "run_metadata.json"
    started_at = utc_now_iso()

    suites = [s.strip() for s in args.suite.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    tasks: list[tuple[str, str, int]] = []
    if "nhanes_like" in suites:
        for scen in args.scenarios.split(","):
            scen = scen.strip()
            if scen in SCENARIO_CONFIGS:
                for sd in seeds:
                    tasks.append(("nhanes_like", scen, sd))
    if "tabular" in suites:
        for ds in args.tabular_datasets.split(","):
            ds = ds.strip()
            if ds in DATASET_REGISTRY:
                for sd in seeds:
                    tasks.append(("tabular", ds, sd))
    if "nhanes_real" in suites:
        for oc in args.nhanes_outcomes.split(","):
            oc = oc.strip()
            for sd in seeds:
                tasks.append(("nhanes_real", oc, sd))

    all_rows: list[dict] = load_existing_rows(out_path) if args.resume else []
    completed = {result_key(row) for row in all_rows}
    if args.resume and all_rows:
        print(f"Resuming from {len(all_rows)} completed rows in {out_path}")
    if not args.resume and failure_path.exists():
        failure_path.write_text("")
    total = len(tasks) * len(methods)
    done = 0
    failed = 0
    skipped = 0
    print(f"Running {total} evaluations ({len(tasks)} task-seeds × {len(methods)} methods) on {args.device}")
    print("=" * 80)

    for suite, name, seed in tasks:
        print(f"\n>>> {suite}/{name} seed={seed}")
        if suite == "nhanes_like":
            data = simulate_nhanes_like(NhanesLikeConfig(seed=seed, **SCENARIO_CONFIGS[name]))
        elif suite == "tabular":
            data = build_tabular_data(name, seed)
        else:
            data = build_nhanes_real(name, seed)
        for method in methods:
            key = (suite, name, seed, method)
            if args.resume and key in completed:
                done += 1
                skipped += 1
                print(f"[{done:4d}/{total}] {method:<18} SKIP existing row")
                continue
            t0 = time.time()
            try:
                r = eval_method(
                    method,
                    data,
                    epochs=args.epochs,
                    device=args.device,
                    n_members=args.n_members,
                    seed=seed,
                    tabpfn_subsample=args.tabpfn_subsample,
                )
                r["suite"] = suite
                r["dataset"] = name
                r["seed"] = seed
                all_rows.append(r)
                completed.add(result_key(r))
                done += 1
                print(f"[{done:4d}/{total}] {method:<18} RMSE={r['prediction']['rmse']:.3f} "
                      f"R2={r['prediction']['r2']:+.3f} t={time.time()-t0:.1f}s")
            except Exception as e:
                done += 1
                failed += 1
                failure = {
                    "time": utc_now_iso(),
                    "suite": suite,
                    "dataset": name,
                    "seed": seed,
                    "method": method,
                    "error_type": type(e).__name__,
                    "error": str(e),
                }
                append_failure(failure_path, failure)
                print(f"[{done:4d}/{total}] {method:<18} FAIL: {type(e).__name__}: {str(e)[:100]}")
            if args.checkpoint_every > 0 and done % args.checkpoint_every == 0:
                write_results_atomic(out_path, all_rows)
                write_metadata(
                    metadata_path,
                    args=args,
                    started_at=started_at,
                    finished_at=None,
                    total_evaluations=total,
                    processed_evaluations=done,
                    successful_rows=len(all_rows),
                    failed_evaluations=failed,
                    skipped_existing=skipped,
                )

    write_results_atomic(out_path, all_rows)
    write_metadata(
        metadata_path,
        args=args,
        started_at=started_at,
        finished_at=utc_now_iso(),
        total_evaluations=total,
        processed_evaluations=done,
        successful_rows=len(all_rows),
        failed_evaluations=failed,
        skipped_existing=skipped,
    )
    print(f"\nSaved {len(all_rows)} rows to {out_path}")
    if failed:
        print(f"Recorded {failed} failures in {failure_path}")


if __name__ == "__main__":
    main()
