"""
Type I error control simulation for DeepMix paper.

Under the null hypothesis (no exposure effect), measures false positive rates
for DeepMix (attention weights, token effects), qgcomp, WQS, and OLS.

Ground truth: y depends ONLY on confounders + noise.
All exposure coefficients are exactly zero.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ._utils import make_confounders_and_exposures


def _generate_null_scenario(
    *,
    n: int,
    p: int,
    k: int,
    seed: int,
    rho: float = 0.3,
    noise_sd: float = 1.0,
    train_frac: float = 0.8,
) -> dict:
    """Generate data where exposures have ZERO effect on outcome."""
    X, C, rng = make_confounders_and_exposures(n=n, p=p, k=k, seed=seed, rho=rho)

    gamma = rng.uniform(0.5, 1.5, size=k) if k else np.zeros(0, dtype=float)
    eps = rng.normal(scale=noise_sd, size=n)
    # y depends ONLY on confounders + noise
    y = C @ gamma + eps

    perm = rng.permutation(n)
    n_tr = int(round(train_frac * n))
    tr, te = perm[:n_tr], perm[n_tr:]

    return {
        "train": {"X": X[tr], "C": C[tr], "y": y[tr]},
        "test": {"X": X[te], "C": C[te], "y": y[te]},
        "truth": {"gamma": gamma},
    }


def _any_significant_exposure(
    importance: np.ndarray,
    threshold_type: str = "relative",
    alpha: float = 0.05,
) -> bool:
    """Check if any exposure is flagged as 'significant' (false positive under null)."""
    imp = np.abs(np.asarray(importance, dtype=float))
    total = float(imp.sum())
    if total <= 0:
        return False
    p = len(imp)
    if threshold_type == "relative":
        # Flag as significant if any exposure gets > 2/p share
        # (i.e. more than twice uniform allocation)
        normed = imp / total
        return bool(np.any(normed > 2.0 / p))
    elif threshold_type == "uniform":
        # Any exposure weight > 1/p (non-trivial contribution)
        normed = imp / total
        return bool(np.max(normed) > 1.5 / p)
    return False


def run_type1_error_simulation(
    *,
    n: int = 500,
    p: int = 10,
    k: int = 3,
    n_replications: int = 200,
    epochs: int = 60,
    out: str | Path | None = None,
    verbose: bool = True,
) -> dict:
    from ..baselines.qgcomp import fit_qgcomp
    from ..baselines.wqs import fit_wqs
    from ..baselines.ols import fit_ols
    from ..models.mixture_transformer import EMTRegressor
    from ..models.imn_regressor import TrainConfig, train_deepmix_early_stopping

    fp_counts = {
        "ols": 0, "qgcomp_psi": 0, "qgcomp_weights": 0,
        "wqs_psi": 0, "wqs_weights": 0,
        "deepmix_token": 0, "deepmix_grad": 0,
    }
    details: list[dict] = []

    t_start = time.monotonic()

    for rep in range(n_replications):
        if verbose and (rep % 20 == 0 or rep == n_replications - 1):
            print(f"[type1] replication {rep+1}/{n_replications}")

        data = _generate_null_scenario(n=n, p=p, k=k, seed=rep)
        Xtr, Ctr, ytr = data["train"]["X"], data["train"]["C"], data["train"]["y"]
        Xte, Cte, yte = data["test"]["X"], data["test"]["C"], data["test"]["y"]

        row: dict = {"rep": rep}

        # --- OLS ---
        feats_tr = np.concatenate([Xtr, Ctr], axis=1)
        ols = fit_ols(feats_tr, ytr)
        ols_exp_coef = ols.coef[:p]
        # Under null, test if any exposure coefficient is "large" relative to SE
        ols_resid = ytr - ols.predict(feats_tr)
        ols_sigma2 = float(np.mean(ols_resid ** 2))
        XtX_inv = np.linalg.inv(
            np.concatenate([np.ones((Xtr.shape[0], 1)), feats_tr], axis=1).T
            @ np.concatenate([np.ones((Xtr.shape[0], 1)), feats_tr], axis=1)
            + 1e-6 * np.eye(feats_tr.shape[1] + 1)
        )
        ols_se = np.sqrt(np.diag(XtX_inv)[1:p+1] * ols_sigma2)
        ols_t = np.abs(ols_exp_coef) / np.clip(ols_se, 1e-12, None)
        ols_fp = bool(np.any(ols_t > 1.96))
        row["ols_fp"] = ols_fp
        row["ols_max_t"] = float(np.max(ols_t))
        if ols_fp:
            fp_counts["ols"] += 1

        # --- qgcomp ---
        qg = fit_qgcomp(X_train=Xtr, C_train=Ctr, y_train=ytr, q=4)
        # psi test: is the overall mixture effect significantly nonzero?
        qg_psi_fp = abs(qg.psi) > 0.5 * float(np.std(ytr)) / float(np.sqrt(len(ytr)))
        row["qgcomp_psi"] = float(qg.psi)
        row["qgcomp_psi_fp"] = bool(qg_psi_fp)
        if qg_psi_fp:
            fp_counts["qgcomp_psi"] += 1
        # weight concentration
        qg_w_fp = _any_significant_exposure(qg.beta_exposures)
        row["qgcomp_weights_fp"] = bool(qg_w_fp)
        if qg_w_fp:
            fp_counts["qgcomp_weights"] += 1

        # --- WQS ---
        wqs = fit_wqs(X_train=Xtr, C_train=Ctr, y_train=ytr, q=4)
        wqs_psi_fp = abs(wqs.psi) > 0.5 * float(np.std(ytr)) / float(np.sqrt(len(ytr)))
        row["wqs_psi"] = float(wqs.psi)
        row["wqs_psi_fp"] = bool(wqs_psi_fp)
        if wqs_psi_fp:
            fp_counts["wqs_psi"] += 1
        wqs_w_fp = _any_significant_exposure(wqs.beta_exposures)
        row["wqs_weights_fp"] = bool(wqs_w_fp)
        if wqs_w_fp:
            fp_counts["wqs_weights"] += 1

        # --- DeepMix (EMT) ---
        import torch

        model = EMTRegressor(
            p=p, k=k, d_model=32, n_heads=4, n_layers=2,
            dropout=0.1, interactions=True,
        )
        cfg = TrainConfig(
            epochs=epochs, lr=1e-3, batch_size=256,
            weight_decay=1e-4, device="cpu", seed=rep,
        )
        n_val = max(1, int(0.15 * Xtr.shape[0]))
        rng_split = np.random.default_rng(rep + 9999)
        perm = rng_split.permutation(Xtr.shape[0])
        vi, ti = perm[:n_val], perm[n_val:]

        train_deepmix_early_stopping(
            model,
            X_train=Xtr[ti], C_train=Ctr[ti], y_train=ytr[ti],
            X_val=Xtr[vi], C_val=Ctr[vi], y_val=ytr[vi],
            sample_weight_train=None, sample_weight_val=None,
            cfg=cfg, patience=15,
        )

        # Token effect importance
        Xte_t = torch.as_tensor(Xte, dtype=torch.float32)
        tok_eff = model.token_effect_mean(Xte_t).numpy()
        dm_tok_fp = _any_significant_exposure(tok_eff)
        row["deepmix_token_fp"] = bool(dm_tok_fp)
        row["deepmix_token_max_share"] = float(
            np.max(np.abs(tok_eff)) / max(1e-12, float(np.abs(tok_eff).sum()))
        )
        if dm_tok_fp:
            fp_counts["deepmix_token"] += 1

        # Gradient importance
        model.eval()
        Xte_t2 = torch.as_tensor(Xte, dtype=torch.float32)
        Cte_t = torch.as_tensor(Cte, dtype=torch.float32)
        Xte_t2.requires_grad_(True)
        y_pred = model(Xte_t2, Cte_t)
        grads = torch.autograd.grad(y_pred.sum(), Xte_t2)[0]
        grad_imp = grads.abs().mean(dim=0).detach().numpy()
        dm_grad_fp = _any_significant_exposure(grad_imp)
        row["deepmix_grad_fp"] = bool(dm_grad_fp)
        if dm_grad_fp:
            fp_counts["deepmix_grad"] += 1

        details.append(row)

    total_time = time.monotonic() - t_start

    # Compute FPR
    fp_rates = {k: v / max(1, n_replications) for k, v in fp_counts.items()}

    summary = {
        "config": {"n": n, "p": p, "k": k, "n_replications": n_replications, "epochs": epochs},
        "false_positive_counts": fp_counts,
        "false_positive_rates": fp_rates,
        "target_alpha": 0.05,
        "total_time_sec": float(total_time),
        "details": details,
    }

    if verbose:
        print(f"\n[type1] === Results (n_rep={n_replications}) ===")
        for method, rate in fp_rates.items():
            status = "OK" if rate <= 0.10 else "HIGH"
            print(f"  {method:25s}: FPR = {rate:.3f}  [{status}]")

    if out is not None:
        p_out = Path(out)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        with open(p_out, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        if verbose:
            print(f"[type1] saved to {p_out}")

    return summary
