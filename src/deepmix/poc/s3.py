from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..baselines.ols import fit_ols
from ..baselines.qgcomp import fit_qgcomp
from ..models.imn_regressor import DeepMixRegressor, TrainConfig, grad_weights, train_deepmix
from ..sim.s3 import simulate_s3_nonlinear_additive


def _mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    return float(np.mean((y_true - y_pred) ** 2))


def run_poc_s3(
    *,
    n: int = 2000,
    p: int = 10,
    k: int = 3,
    seed: int = 0,
    rho: float = 0.3,
    noise_sd: float = 1.0,
    epochs: int = 300,
    lr: float = 1e-3,
    batch_size: int = 256,
    q: int = 4,
    device: str = "auto",
    out_path: Path | None = None,
) -> dict:
    sim = simulate_s3_nonlinear_additive(n=n, p=p, k=k, seed=seed, rho=rho, noise_sd=noise_sd)
    Xtr, Ctr, ytr = sim["train"]["X"], sim["train"]["C"], sim["train"]["y"]
    Xte, Cte, yte = sim["test"]["X"], sim["test"]["C"], sim["test"]["y"]

    # OLS baseline (linear only).
    feats_tr = np.concatenate([Xtr, Ctr], axis=1) if k else Xtr
    feats_te = np.concatenate([Xte, Cte], axis=1) if k else Xte
    ols = fit_ols(feats_tr, ytr)
    yhat_ols = ols.predict(feats_te)

    # qg-comp baseline.
    qg = fit_qgcomp(X_train=Xtr, C_train=Ctr if k else None, y_train=ytr, q=q)
    yhat_qg = qg.predict(Xte, Cte if k else None)

    # DeepMix (nonlinear additive).
    model = DeepMixRegressor(p=p, k=k, hidden_dim=32, interactions=False)
    cfg = TrainConfig(epochs=epochs, lr=lr, batch_size=batch_size, seed=seed, device=device)
    history = train_deepmix(model, X_train=Xtr, C_train=Ctr if k else None, y_train=ytr, cfg=cfg, verbose=False)
    yhat_dm = model.predict(Xte, Cte if k else None, device=device)

    w_dm = grad_weights(model, X=Xte, C=Cte if k else None, device=device, clamp_positive=True)
    w_ols = np.clip(ols.coef[:p].copy(), a_min=0.0, a_max=None)
    w_ols = w_ols / float(w_ols.sum()) if float(w_ols.sum()) > 0 else np.zeros_like(w_ols)
    w_qg = np.clip(qg.weights.copy(), a_min=0.0, a_max=None)
    w_qg = w_qg / float(w_qg.sum()) if float(w_qg.sum()) > 0 else np.zeros_like(w_qg)

    exposures = [f"X{i+1}" for i in range(p)]
    order = np.argsort(-w_dm)
    rows = [
        {
            "exposure": exposures[j],
            "deepmix_grad": float(w_dm[j]),
            "ols": float(w_ols[j]),
            "qgcomp": float(w_qg[j]),
        }
        for j in order
    ]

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
            "a_linear": [float(x) for x in sim["truth"]["a_linear"].tolist()],
            "b_quad": [float(x) for x in sim["truth"]["b_quad"].tolist()],
            "beta_confounders": [float(x) for x in sim["truth"]["beta_confounders"].tolist()],
        },
        "metrics": {
            "deepmix": {"mse_test": _mse(yte, yhat_dm)},
            "ols": {"mse_test": _mse(yte, yhat_ols)},
            "qgcomp": {"mse_test": _mse(yte, yhat_qg)},
        },
        "weights": {"rows": rows},
        "deepmix_train": {"history": history[-5:]},
    }

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    return report

