from __future__ import annotations

from typing import Any

import numpy as np

from .preprocessing import _mse


def _evaluate_missing_robustness(
    *,
    Xte: np.ndarray,
    Xtr: np.ndarray,
    Cte: np.ndarray | None,
    yte: np.ndarray,
    rates: list[float],
    repeats: int,
    seed: int,
    ols: Any,
    qg: Any,
    wqs: Any,
    model: Any,
    device: str,
    deepmix_linear_head: bool,
    x_to_dm: Any,
    clean_mse: dict[str, float],
) -> dict[str, Any]:
    """
    MCAR missingness robustness on exposure block with train-median imputation.
    """
    n, p = Xte.shape
    med = np.median(np.asarray(Xtr, dtype=float), axis=0)
    rng = np.random.default_rng(int(seed))

    rows: list[dict[str, float | int]] = []
    for r in rates:
        rate = float(r)
        dm_mse_rep: list[float] = []
        ols_mse_rep: list[float] = []
        qg_mse_rep: list[float] = []
        wqs_mse_rep: list[float] = []

        for _ in range(int(repeats)):
            mask = rng.random((n, p)) < rate
            Xmiss = np.asarray(Xte, dtype=float).copy()
            Xmiss[mask] = np.nan
            Ximp = np.where(np.isnan(Xmiss), med.reshape(1, -1), Xmiss)

            feats_imp = Ximp if Cte is None else np.concatenate([Ximp, Cte], axis=1)
            yhat_ols_m = ols.predict(feats_imp)
            yhat_qg_m = qg.predict(Ximp, Cte)
            yhat_wqs_m = wqs.predict(Ximp, Cte)

            Ximp_dm = np.asarray(x_to_dm(Ximp), dtype=float)
            yhat_dm_resid_m = model.predict(Ximp_dm, Cte, device=device)
            yhat_dm_m = yhat_ols_m + yhat_dm_resid_m if deepmix_linear_head else yhat_dm_resid_m

            dm_mse_rep.append(_mse(yte, yhat_dm_m))
            ols_mse_rep.append(_mse(yte, yhat_ols_m))
            qg_mse_rep.append(_mse(yte, yhat_qg_m))
            wqs_mse_rep.append(_mse(yte, yhat_wqs_m))

        dm_mean = float(np.mean(dm_mse_rep))
        ols_mean = float(np.mean(ols_mse_rep))
        qg_mean = float(np.mean(qg_mse_rep))
        wqs_mean = float(np.mean(wqs_mse_rep))
        rows.append(
            {
                "missing_rate": float(rate),
                "repeats": int(repeats),
                "deepmix_mse_mean": dm_mean,
                "deepmix_mse_std": float(np.std(dm_mse_rep)),
                "deepmix_delta_vs_clean": dm_mean - float(clean_mse["deepmix"]),
                "ols_mse_mean": ols_mean,
                "ols_mse_std": float(np.std(ols_mse_rep)),
                "ols_delta_vs_clean": ols_mean - float(clean_mse["ols"]),
                "qgcomp_mse_mean": qg_mean,
                "qgcomp_mse_std": float(np.std(qg_mse_rep)),
                "qgcomp_delta_vs_clean": qg_mean - float(clean_mse["qgcomp"]),
                "wqs_mse_mean": wqs_mean,
                "wqs_mse_std": float(np.std(wqs_mse_rep)),
                "wqs_delta_vs_clean": wqs_mean - float(clean_mse["wqs"]),
            }
        )

    return {
        "enabled": True,
        "type": "mcar_exposure_missingness",
        "imputation": "train_median",
        "rows": rows,
    }


def _evaluate_noise_robustness(
    *,
    Xte: np.ndarray,
    Cte: np.ndarray | None,
    yte: np.ndarray,
    sigmas: list[float],
    repeats: int,
    seed: int,
    ols: Any,
    qg: Any,
    wqs: Any,
    model: Any,
    device: str,
    deepmix_linear_head: bool,
    x_to_dm: Any,
    clean_mse: dict[str, float],
) -> dict[str, Any]:
    """
    Additive Gaussian exposure-noise robustness on test set.
    """
    n, p = Xte.shape
    rng = np.random.default_rng(int(seed))

    rows: list[dict[str, float | int]] = []
    for s in sigmas:
        sigma = float(s)
        dm_mse_rep: list[float] = []
        ols_mse_rep: list[float] = []
        qg_mse_rep: list[float] = []
        wqs_mse_rep: list[float] = []

        for _ in range(int(repeats)):
            if sigma > 0.0:
                Xn = np.asarray(Xte, dtype=float) + rng.normal(0.0, sigma, size=(n, p))
            else:
                Xn = np.asarray(Xte, dtype=float).copy()

            feats_n = Xn if Cte is None else np.concatenate([Xn, Cte], axis=1)
            yhat_ols_n = ols.predict(feats_n)
            yhat_qg_n = qg.predict(Xn, Cte)
            yhat_wqs_n = wqs.predict(Xn, Cte)

            Xn_dm = np.asarray(x_to_dm(Xn), dtype=float)
            yhat_dm_resid_n = model.predict(Xn_dm, Cte, device=device)
            yhat_dm_n = yhat_ols_n + yhat_dm_resid_n if deepmix_linear_head else yhat_dm_resid_n

            dm_mse_rep.append(_mse(yte, yhat_dm_n))
            ols_mse_rep.append(_mse(yte, yhat_ols_n))
            qg_mse_rep.append(_mse(yte, yhat_qg_n))
            wqs_mse_rep.append(_mse(yte, yhat_wqs_n))

        dm_mean = float(np.mean(dm_mse_rep))
        ols_mean = float(np.mean(ols_mse_rep))
        qg_mean = float(np.mean(qg_mse_rep))
        wqs_mean = float(np.mean(wqs_mse_rep))
        rows.append(
            {
                "noise_sigma": float(sigma),
                "repeats": int(repeats),
                "deepmix_mse_mean": dm_mean,
                "deepmix_mse_std": float(np.std(dm_mse_rep)),
                "deepmix_delta_vs_clean": dm_mean - float(clean_mse["deepmix"]),
                "ols_mse_mean": ols_mean,
                "ols_mse_std": float(np.std(ols_mse_rep)),
                "ols_delta_vs_clean": ols_mean - float(clean_mse["ols"]),
                "qgcomp_mse_mean": qg_mean,
                "qgcomp_mse_std": float(np.std(qg_mse_rep)),
                "qgcomp_delta_vs_clean": qg_mean - float(clean_mse["qgcomp"]),
                "wqs_mse_mean": wqs_mean,
                "wqs_mse_std": float(np.std(wqs_mse_rep)),
                "wqs_delta_vs_clean": wqs_mean - float(clean_mse["wqs"]),
            }
        )

    return {
        "enabled": True,
        "type": "gaussian_exposure_noise",
        "rows": rows,
    }
