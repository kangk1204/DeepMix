from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..baselines.ols import fit_ols
from ..baselines.qgcomp import fit_qgcomp
from ..models.imn_regressor import DeepMixRegressor, TrainConfig, grad_weights, train_deepmix
from ..sim.s1 import simulate_s1_linear_additive


def _mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    return float(np.mean((y_true - y_pred) ** 2))


def run_poc_s1(
    *,
    n: int = 2000,
    p: int = 10,
    k: int = 3,
    seed: int = 0,
    rho: float = 0.3,
    noise_sd: float = 1.0,
    epochs: int = 200,
    lr: float = 1e-3,
    batch_size: int = 256,
    q: int = 4,
    device: str = "auto",
    out_path: Path | None = None,
) -> dict:
    sim = simulate_s1_linear_additive(n=n, p=p, k=k, seed=seed, rho=rho, noise_sd=noise_sd)
    Xtr, Ctr, ytr = sim["train"]["X"], sim["train"]["C"], sim["train"]["y"]
    Xte, Cte, yte = sim["test"]["X"], sim["test"]["C"], sim["test"]["y"]

    # Baseline: OLS on raw continuous exposures + confounders.
    feats_tr = np.concatenate([Xtr, Ctr], axis=1) if k else Xtr
    feats_te = np.concatenate([Xte, Cte], axis=1) if k else Xte
    ols = fit_ols(feats_tr, ytr)
    yhat_ols = ols.predict(feats_te)

    beta_true = sim["truth"]["beta_exposures"]
    w_true = beta_true / float(beta_true.sum())
    w_ols = ols.coef[:p].copy()
    w_ols = np.clip(w_ols, a_min=0.0, a_max=None)
    w_ols = w_ols / float(w_ols.sum()) if float(w_ols.sum()) > 0 else np.zeros_like(w_ols)

    # Baseline: qg-comp quantile + OLS.
    qg = fit_qgcomp(X_train=Xtr, C_train=Ctr if k else None, y_train=ytr, q=q)
    yhat_qg = qg.predict(Xte, Cte if k else None)
    w_qg = qg.weights.copy()
    w_qg = np.clip(w_qg, a_min=0.0, a_max=None)
    w_qg = w_qg / float(w_qg.sum()) if float(w_qg.sum()) > 0 else np.zeros_like(w_qg)

    # DeepMix: IMN regressor.
    model = DeepMixRegressor(p=p, k=k, hidden_dim=32)
    cfg = TrainConfig(epochs=epochs, lr=lr, batch_size=batch_size, seed=seed, device=device)
    history = train_deepmix(model, X_train=Xtr, C_train=Ctr if k else None, y_train=ytr, cfg=cfg, verbose=False)
    yhat_dm = model.predict(Xte, Cte if k else None, device=device)
    w_dm = grad_weights(model, X=Xte, C=Cte if k else None, device=device, clamp_positive=True)

    exposures = [f"X{i+1}" for i in range(p)]
    order = np.argsort(-w_true)
    rows = []
    for j in order:
        rows.append(
            {
                "exposure": exposures[j],
                "true": float(w_true[j]),
                "ols": float(w_ols[j]),
                "qgcomp": float(w_qg[j]),
                "deepmix_grad": float(w_dm[j]),
            }
        )

    report = {
        "config": {
            "n": int(n),
            "p": int(p),
            "k": int(k),
            "seed": int(seed),
            "rho": float(rho),
            "noise_sd": float(noise_sd),
            "epochs": int(epochs),
            "lr": float(lr),
            "batch_size": int(batch_size),
            "q": int(q),
            "device": str(device),
        },
        "truth": {
            "beta_exposures": [float(x) for x in beta_true.tolist()],
            "beta_confounders": [float(x) for x in sim["truth"]["beta_confounders"].tolist()],
            "psi": float(beta_true.sum()),
        },
        "metrics": {
            "deepmix": {"mse_test": _mse(yte, yhat_dm)},
            "ols": {"mse_test": _mse(yte, yhat_ols)},
            "qgcomp": {"mse_test": _mse(yte, yhat_qg)},
        },
        "weights": {
            "rows": rows,
            "corr": {
                "ols_vs_true": float(np.corrcoef(w_true, w_ols)[0, 1]),
                "qgcomp_vs_true": float(np.corrcoef(w_true, w_qg)[0, 1]),
                "deepmix_vs_true": float(np.corrcoef(w_true, w_dm)[0, 1]),
            },
        },
        "deepmix_train": {"history": history[-5:]},  # keep report small
    }

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    return report

