from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..baselines.ols import fit_ols
from ..baselines.qgcomp import fit_qgcomp
from ..models.imn_regressor import DeepMixRegressor, TrainConfig, train_deepmix
from ..sim.s4 import simulate_s4_nonlinear_with_interactions


def _mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    return float(np.mean((y_true - y_pred) ** 2))


def run_poc_s4(
    *,
    n: int = 2000,
    p: int = 10,
    k: int = 3,
    seed: int = 0,
    rho: float = 0.3,
    noise_sd: float = 1.0,
    n_interactions: int = 3,
    epochs: int = 400,
    lr: float = 1e-3,
    batch_size: int = 256,
    q: int = 4,
    device: str = "auto",
    out_path: Path | None = None,
) -> dict:
    sim = simulate_s4_nonlinear_with_interactions(
        n=n,
        p=p,
        k=k,
        seed=seed,
        rho=rho,
        noise_sd=noise_sd,
        n_interactions=n_interactions,
    )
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

    # DeepMix additive.
    dm_add = DeepMixRegressor(p=p, k=k, hidden_dim=32, interactions=False)
    cfg_add = TrainConfig(epochs=epochs, lr=lr, batch_size=batch_size, seed=seed, device=device)
    train_deepmix(dm_add, X_train=Xtr, C_train=Ctr if k else None, y_train=ytr, cfg=cfg_add, verbose=False)
    yhat_dm_add = dm_add.predict(Xte, Cte if k else None, device=device)

    # DeepMix with interactions.
    dm_int = DeepMixRegressor(
        p=p,
        k=k,
        hidden_dim=32,
        interactions=True,
        interaction_embed_dim=16,
        interaction_pair_hidden_dim=32,
    )
    cfg_int = TrainConfig(epochs=epochs, lr=lr, batch_size=batch_size, seed=seed, device=device)
    train_deepmix(dm_int, X_train=Xtr, C_train=Ctr if k else None, y_train=ytr, cfg=cfg_int, verbose=False)
    yhat_dm_int = dm_int.predict(Xte, Cte if k else None, device=device)

    # Interaction discovery (attention).
    top_pairs: list[dict[str, object]] = []
    if dm_int.interaction_module is not None:
        import torch

        dev = cfg_int.device
        X_t = torch.as_tensor(np.asarray(Xte, dtype=np.float32))
        X_t = X_t.to(dm_int.bias.device)
        attn_mean = dm_int.interaction_module.attention_mean(X_t).detach().cpu().numpy()
        # Upper triangular pairs.
        pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
        w = np.array([attn_mean[i, j] for i, j in pairs], dtype=float)
        order = np.argsort(-w)
        for idx in order[: min(10, len(order))]:
            i, j = pairs[int(idx)]
            top_pairs.append(
                {
                    "pair": [f"X{i+1}", f"X{j+1}"],
                    "weight": float(w[int(idx)]),
                }
            )

    truth_pairs = [(int(i), int(j)) for (i, j) in sim["truth"]["interaction_pairs"]]
    truth_pairs_named = [[f"X{i+1}", f"X{j+1}"] for i, j in truth_pairs]

    report = {
        "config": {
            "n": int(n),
            "p": int(p),
            "k": int(k),
            "seed": int(seed),
            "rho": float(rho),
            "noise_sd": float(noise_sd),
            "n_interactions": int(n_interactions),
            "epochs": int(epochs),
            "lr": float(lr),
            "batch_size": int(batch_size),
            "q": int(q),
            "device": str(device),
        },
        "truth": {
            "interaction_pairs": truth_pairs_named,
            "interaction_theta": [float(x) for x in sim["truth"]["interaction_theta"].tolist()],
        },
        "metrics": {
            "deepmix_additive": {"mse_test": _mse(yte, yhat_dm_add)},
            "deepmix_interaction": {"mse_test": _mse(yte, yhat_dm_int)},
            "ols": {"mse_test": _mse(yte, yhat_ols)},
            "qgcomp": {"mse_test": _mse(yte, yhat_qg)},
        },
        "interactions": {"top_attention_pairs": top_pairs},
    }

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    return report

