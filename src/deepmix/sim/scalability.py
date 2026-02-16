"""
High-dimensional scalability simulation for DeepMix paper.

Tests DeepMix (EMT), OLS, qgcomp, and WQS with p = 20, 50, 100 exposures.
Measures: MSE recovery, variable selection accuracy (TPR/FPR), wall-clock time.

Ground truth: sparse linear + quadratic + 3 pairwise interactions.
  - First `p_active` exposures have nonzero effects; rest are noise.
  - Correlated exposures (Toeplitz rho=0.3).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ._utils import make_confounders_and_exposures


def _generate_sparse_mixture(
    *,
    n: int,
    p: int,
    k: int,
    p_active: int,
    n_interactions: int,
    seed: int,
    rho: float = 0.3,
    noise_sd: float = 1.0,
    train_frac: float = 0.8,
) -> dict:
    X, C, rng = make_confounders_and_exposures(n=n, p=p, k=k, seed=seed, rho=rho)

    # Active exposures: first p_active have effects
    p_act = min(int(p_active), p)
    a = np.zeros(p, dtype=float)
    b = np.zeros(p, dtype=float)
    a[:p_act] = rng.uniform(0.3, 0.8, size=p_act)
    b[:p_act] = rng.uniform(0.1, 0.4, size=p_act)

    # Sparse interactions among active exposures
    active_pairs = [(i, j) for i in range(p_act) for j in range(i + 1, p_act)]
    n_int = min(int(n_interactions), len(active_pairs))
    sel = rng.choice(len(active_pairs), size=n_int, replace=False)
    pairs = [active_pairs[int(i)] for i in sel]
    theta = rng.uniform(0.3, 0.7, size=n_int)

    inter = np.zeros(n, dtype=float)
    for (i, j), t in zip(pairs, theta, strict=True):
        inter += float(t) * X[:, i] * X[:, j]

    gamma = rng.uniform(-0.5, 0.5, size=k) if k else np.zeros(0, dtype=float)
    eps = rng.normal(scale=noise_sd, size=n)
    y = X @ a + (X ** 2 - 1.0) @ b + inter + C @ gamma + eps

    perm = rng.permutation(n)
    n_tr = int(round(train_frac * n))
    tr, te = perm[:n_tr], perm[n_tr:]

    active_set = set(range(p_act))
    return {
        "train": {"X": X[tr], "C": C[tr], "y": y[tr]},
        "test": {"X": X[te], "C": C[te], "y": y[te]},
        "truth": {
            "a_linear": a, "b_quad": b,
            "interaction_pairs": pairs, "interaction_theta": theta,
            "active_set": active_set, "p_active": p_act,
        },
    }


def _mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def _variable_selection_metrics(
    importance: np.ndarray, active_set: set, threshold_frac: float = 0.1
) -> dict:
    imp = np.abs(np.asarray(importance, dtype=float))
    total = float(imp.sum())
    if total <= 0:
        return {"tpr": 0.0, "fpr": 0.0, "precision": 0.0}
    normed = imp / total
    cutoff = float(threshold_frac) / len(imp)
    selected = set(int(i) for i in range(len(imp)) if normed[i] > cutoff)
    p_act = len(active_set)
    p_inact = len(imp) - p_act
    tp = len(selected & active_set)
    fp = len(selected - active_set)
    tpr = tp / max(1, p_act)
    fpr = fp / max(1, p_inact)
    precision = tp / max(1, len(selected))
    return {"tpr": float(tpr), "fpr": float(fpr), "precision": float(precision)}


def run_scalability_simulation(
    *,
    p_values: list[int] | None = None,
    n: int = 2000,
    k: int = 3,
    p_active: int = 5,
    n_interactions: int = 3,
    n_seeds: int = 5,
    epochs: int = 100,
    out: str | Path | None = None,
    verbose: bool = True,
) -> dict:
    if p_values is None:
        p_values = [20, 50, 100]

    from ..baselines.qgcomp import fit_qgcomp
    from ..baselines.wqs import fit_wqs
    from ..baselines.ols import fit_ols
    from ..models.mixture_transformer import EMTRegressor
    from ..models.imn_regressor import TrainConfig, train_deepmix_early_stopping

    results: list[dict] = []

    for p in p_values:
        for seed in range(n_seeds):
            if verbose:
                print(f"[scalability] p={p}, seed={seed}")

            data = _generate_sparse_mixture(
                n=n, p=p, k=k, p_active=p_active,
                n_interactions=n_interactions, seed=seed,
            )
            Xtr, Ctr, ytr = data["train"]["X"], data["train"]["C"], data["train"]["y"]
            Xte, Cte, yte = data["test"]["X"], data["test"]["C"], data["test"]["y"]
            active_set = data["truth"]["active_set"]

            row: dict = {"p": p, "seed": seed, "p_active": p_active, "n": n}

            # --- OLS ---
            t0 = time.monotonic()
            feats_tr = np.concatenate([Xtr, Ctr], axis=1)
            feats_te = np.concatenate([Xte, Cte], axis=1)
            ols = fit_ols(feats_tr, ytr)
            row["ols_time"] = time.monotonic() - t0
            row["ols_mse"] = _mse(yte, ols.predict(feats_te))
            ols_imp = np.abs(ols.coef[:p])
            vs = _variable_selection_metrics(ols_imp, active_set)
            row["ols_tpr"] = vs["tpr"]
            row["ols_fpr"] = vs["fpr"]

            # --- qgcomp ---
            t0 = time.monotonic()
            qg = fit_qgcomp(X_train=Xtr, C_train=Ctr, y_train=ytr, q=4)
            row["qgcomp_time"] = time.monotonic() - t0
            row["qgcomp_mse"] = _mse(yte, qg.predict(Xte, Cte))
            vs = _variable_selection_metrics(qg.beta_exposures, active_set)
            row["qgcomp_tpr"] = vs["tpr"]
            row["qgcomp_fpr"] = vs["fpr"]

            # --- WQS ---
            t0 = time.monotonic()
            wqs = fit_wqs(X_train=Xtr, C_train=Ctr, y_train=ytr, q=4)
            row["wqs_time"] = time.monotonic() - t0
            row["wqs_mse"] = _mse(yte, wqs.predict(Xte, Cte))
            vs = _variable_selection_metrics(wqs.beta_exposures, active_set)
            row["wqs_tpr"] = vs["tpr"]
            row["wqs_fpr"] = vs["fpr"]

            # --- DeepMix (EMT) ---
            d_model = 32 if p <= 50 else 64
            n_heads = 4
            t0 = time.monotonic()
            model = EMTRegressor(
                p=p, k=k, d_model=d_model, n_heads=n_heads, n_layers=2,
                dropout=0.1, interactions=True,
            )
            cfg = TrainConfig(
                epochs=epochs, lr=1e-3, batch_size=256,
                weight_decay=1e-5, device="cpu", seed=seed,
            )
            n_val = max(1, int(0.15 * Xtr.shape[0]))
            rng_split = np.random.default_rng(seed + 999)
            perm = rng_split.permutation(Xtr.shape[0])
            vi, ti = perm[:n_val], perm[n_val:]

            train_deepmix_early_stopping(
                model,
                X_train=Xtr[ti], C_train=Ctr[ti], y_train=ytr[ti],
                X_val=Xtr[vi], C_val=Ctr[vi], y_val=ytr[vi],
                sample_weight_train=None, sample_weight_val=None,
                cfg=cfg, patience=20,
            )
            row["deepmix_time"] = time.monotonic() - t0

            pred = model.predict(Xte, Cte, device="cpu")
            row["deepmix_mse"] = _mse(yte, pred)

            # Variable selection via token effects + attention
            import torch
            Xte_t = torch.as_tensor(Xte, dtype=torch.float32)
            tok_eff = model.token_effect_mean(Xte_t).numpy()
            vs = _variable_selection_metrics(tok_eff, active_set)
            row["deepmix_tpr"] = vs["tpr"]
            row["deepmix_fpr"] = vs["fpr"]

            results.append(row)

            if verbose:
                print(
                    f"  OLS mse={row['ols_mse']:.3f} | "
                    f"qgcomp mse={row['qgcomp_mse']:.3f} | "
                    f"WQS mse={row['wqs_mse']:.3f} | "
                    f"DeepMix mse={row['deepmix_mse']:.3f}"
                )

    # Aggregate
    summary: dict = {"per_run": results, "aggregated": []}
    for p in p_values:
        rows_p = [r for r in results if r["p"] == p]
        agg: dict = {"p": p, "n_seeds": len(rows_p)}
        for model_name in ["ols", "qgcomp", "wqs", "deepmix"]:
            mse_vals = [r[f"{model_name}_mse"] for r in rows_p]
            tpr_vals = [r[f"{model_name}_tpr"] for r in rows_p]
            fpr_vals = [r[f"{model_name}_fpr"] for r in rows_p]
            time_vals = [r[f"{model_name}_time"] for r in rows_p]
            agg[f"{model_name}_mse_mean"] = float(np.mean(mse_vals))
            agg[f"{model_name}_mse_std"] = float(np.std(mse_vals))
            agg[f"{model_name}_tpr_mean"] = float(np.mean(tpr_vals))
            agg[f"{model_name}_fpr_mean"] = float(np.mean(fpr_vals))
            agg[f"{model_name}_time_mean"] = float(np.mean(time_vals))
        summary["aggregated"].append(agg)

    if out is not None:
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        if verbose:
            print(f"[scalability] saved to {p}")

    return summary
