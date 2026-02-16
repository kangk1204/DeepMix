from __future__ import annotations

from typing import Any

import numpy as np

from ..models.imn_regressor import DeepMixRegressor


def _deepmix_mean_grads(
    model: DeepMixRegressor,
    *,
    X: np.ndarray,
    C: np.ndarray | None,
    device: str,
) -> np.ndarray:
    # Keep this local to avoid exporting too many low-level utilities early.
    import torch

    dev = device
    model.to(dev)
    model.eval()

    X_t = torch.as_tensor(np.asarray(X, dtype=np.float32), device=dev)
    X_t.requires_grad_(True)
    if model.k:
        if C is None:
            raise ValueError("C is required when model.k > 0")
        C_t = torch.as_tensor(np.asarray(C, dtype=np.float32), device=dev)
        y = model(X_t, C_t)
    else:
        y = model(X_t, None)

    grads = torch.autograd.grad(y.sum(), X_t, retain_graph=False, create_graph=False)[0]
    return grads.mean(dim=0).detach().cpu().numpy().astype(float)


def _deepmix_overall_effect_delta(
    model: DeepMixRegressor,
    *,
    X: np.ndarray,
    C: np.ndarray | None,
    device: str,
    delta: float = 1.0,
) -> float:
    """
    Average overall effect of increasing all exposures by `delta` (in standardized units).
    """
    y0 = model.predict(X, C, device=device)
    y1 = model.predict(X + float(delta), C, device=device)
    return float(np.mean((y1 - y0) / float(delta)))


def _deepmix_predict_mc_dropout(
    model: DeepMixRegressor,
    *,
    X: np.ndarray,
    C: np.ndarray | None,
    device: str,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    MC-dropout predictive distribution for uncertainty summaries.
    """
    import torch

    if int(n_samples) <= 0:
        raise ValueError("n_samples must be > 0 for MC dropout")

    dev = device
    model.to(dev)
    model.train()  # Enable dropout at inference.
    X_t = torch.as_tensor(np.asarray(X, dtype=np.float32), device=dev)
    C_t = None if C is None else torch.as_tensor(np.asarray(C, dtype=np.float32), device=dev)

    draws: list[np.ndarray] = []
    with torch.no_grad():
        for _ in range(int(n_samples)):
            y = model(X_t, C_t).detach().cpu().numpy().astype(float)
            draws.append(y)
    model.eval()
    arr = np.stack(draws, axis=0)  # (S, n)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    lo = np.quantile(arr, 0.025, axis=0)
    hi = np.quantile(arr, 0.975, axis=0)
    return mean, std, lo, hi


def _build_interaction_surfaces(
    *,
    model: DeepMixRegressor,
    X_ref: np.ndarray,
    C_ref: np.ndarray | None,
    exposures: list[str],
    top_pairs: list[dict[str, object]],
    device: str,
    grid_size: int,
    max_pairs: int,
    deepmix_linear_head: bool,
    ols: Any,
    x_model_transform: Any | None = None,
) -> list[dict[str, object]]:
    """
    Build 2D dose-response surfaces for top interaction pairs.
    """
    if not top_pairs or int(max_pairs) <= 0:
        return []
    p = int(X_ref.shape[1])
    exp_to_idx = {name: i for i, name in enumerate(exposures)}
    x_mean = np.mean(X_ref, axis=0)
    c_mean = None if C_ref is None else np.mean(C_ref, axis=0)

    out: list[dict[str, object]] = []
    for row in top_pairs[: int(max_pairs)]:
        pair = row.get("pair", [])
        if not isinstance(pair, list) or len(pair) != 2:
            continue
        e1, e2 = str(pair[0]), str(pair[1])
        if e1 not in exp_to_idx or e2 not in exp_to_idx:
            continue
        i, j = exp_to_idx[e1], exp_to_idx[e2]
        xi = np.linspace(float(np.quantile(X_ref[:, i], 0.05)), float(np.quantile(X_ref[:, i], 0.95)), int(grid_size))
        xj = np.linspace(float(np.quantile(X_ref[:, j], 0.05)), float(np.quantile(X_ref[:, j], 0.95)), int(grid_size))

        m = int(grid_size) * int(grid_size)
        Xg = np.repeat(x_mean.reshape(1, -1), m, axis=0)
        Cg = None if c_mean is None else np.repeat(c_mean.reshape(1, -1), m, axis=0)

        idx = 0
        for a in xi:
            for b in xj:
                Xg[idx, i] = float(a)
                Xg[idx, j] = float(b)
                idx += 1

        Xg_model = Xg if x_model_transform is None else np.asarray(x_model_transform(Xg), dtype=float)
        y = model.predict(Xg_model, Cg, device=device)
        if deepmix_linear_head:
            feats = Xg if Cg is None else np.concatenate([Xg, Cg], axis=1)
            y = y + ols.predict(feats)
        y2d = y.reshape(int(grid_size), int(grid_size))
        out.append(
            {
                "pair": [e1, e2],
                "x1_grid": xi.astype(float).tolist(),
                "x2_grid": xj.astype(float).tolist(),
                "yhat_grid": y2d.astype(float).tolist(),
            }
        )
    return out


def _build_univariate_dose_response_curves(
    *,
    model: DeepMixRegressor,
    X_ref: np.ndarray,
    C_ref: np.ndarray | None,
    exposures: list[str],
    device: str,
    grid_size: int,
    deepmix_linear_head: bool,
    ols: Any,
    x_model_transform: Any | None = None,
) -> list[dict[str, object]]:
    """
    Build 1D dose-response curves for each exposure while holding others fixed at mean.
    """
    if int(grid_size) < 3:
        return []
    x_mean = np.mean(np.asarray(X_ref, dtype=float), axis=0)
    c_mean = None if C_ref is None else np.mean(np.asarray(C_ref, dtype=float), axis=0)
    out: list[dict[str, object]] = []

    for i, name in enumerate(exposures):
        x_grid = np.linspace(
            float(np.quantile(X_ref[:, i], 0.05)),
            float(np.quantile(X_ref[:, i], 0.95)),
            int(grid_size),
        )
        Xg = np.repeat(x_mean.reshape(1, -1), int(grid_size), axis=0)
        Xg[:, i] = x_grid
        Cg = None if c_mean is None else np.repeat(c_mean.reshape(1, -1), int(grid_size), axis=0)

        Xg_model = Xg if x_model_transform is None else np.asarray(x_model_transform(Xg), dtype=float)
        yhat = model.predict(Xg_model, Cg, device=device)
        if deepmix_linear_head:
            feats = Xg if Cg is None else np.concatenate([Xg, Cg], axis=1)
            yhat = yhat + ols.predict(feats)
        yhat = np.asarray(yhat, dtype=float).reshape(-1)
        y0 = float(np.mean(yhat))
        diff = np.diff(yhat)
        out.append(
            {
                "exposure": str(name),
                "x_grid": x_grid.astype(float).tolist(),
                "yhat_grid": yhat.astype(float).tolist(),
                "yhat_centered": (yhat - y0).astype(float).tolist(),
                "trend": {
                    "mean_slope": float(np.mean(diff) if diff.size else 0.0),
                    "monotone_increasing_frac": float(np.mean(diff >= 0.0) if diff.size else 1.0),
                    "monotone_decreasing_frac": float(np.mean(diff <= 0.0) if diff.size else 1.0),
                },
            }
        )
    return out


def _compute_deepmix_shap(
    *,
    model: DeepMixRegressor,
    Xtr: np.ndarray,
    Xte: np.ndarray,
    Ctr: np.ndarray | None,
    Cte: np.ndarray | None,
    yte: np.ndarray,
    exposures: list[str],
    confounders: list[str],
    ols: Any,
    deepmix_linear_head: bool,
    x_model_transform: Any,
    can_use_gradient: bool,
    method: str,
    max_samples: int,
    background_samples: int,
    kernel_nsamples: int,
    seed: int,
    device: str,
) -> dict[str, Any]:
    """
    Compute DeepMix SHAP values on combined exposure+confounder features.
    """
    try:
        import shap
    except ModuleNotFoundError:
        return {"enabled": False, "error": "shap is not installed"}

    p = int(np.asarray(Xte, dtype=float).shape[1])
    k = 0 if Cte is None else int(np.asarray(Cte, dtype=float).shape[1])
    feature_names = [str(x) for x in exposures] + [str(c) for c in confounders]

    Xtr2 = np.asarray(Xtr, dtype=float)
    Xte2 = np.asarray(Xte, dtype=float)
    if k > 0:
        Ctr2 = np.asarray(Ctr, dtype=float)
        Cte2 = np.asarray(Cte, dtype=float)
        feats_tr = np.concatenate([Xtr2, Ctr2], axis=1)
        feats_te = np.concatenate([Xte2, Cte2], axis=1)
    else:
        feats_tr = Xtr2
        feats_te = Xte2

    n_bg = max(1, min(int(background_samples), int(feats_tr.shape[0])))
    n_ev = max(1, min(int(max_samples), int(feats_te.shape[0])))
    rng = np.random.default_rng(int(seed) + 7919)
    bg_idx = rng.choice(feats_tr.shape[0], size=n_bg, replace=False)
    ev_idx = rng.choice(feats_te.shape[0], size=n_ev, replace=False)
    X_bg = np.asarray(feats_tr[bg_idx], dtype=float)
    X_ev = np.asarray(feats_te[ev_idx], dtype=float)
    y_ev = np.asarray(yte, dtype=float).reshape(-1)[ev_idx]

    def _predict_np(feats: np.ndarray) -> np.ndarray:
        f = np.asarray(feats, dtype=float)
        if f.ndim == 1:
            f = f.reshape(1, -1)
        x = f[:, :p]
        c = None if k == 0 else f[:, p : p + k]
        x_model = np.asarray(x_model_transform(x), dtype=float)
        yhat = np.asarray(model.predict(x_model, c, device=device), dtype=float).reshape(-1)
        if deepmix_linear_head:
            yhat = yhat + np.asarray(ols.predict(f), dtype=float).reshape(-1)
        return yhat

    m0 = str(method).strip().lower()
    if m0 not in ("auto", "gradient", "kernel"):
        return {"enabled": False, "error": f"Unsupported deepmix SHAP method: {method}"}
    resolved = ("gradient" if can_use_gradient else "kernel") if m0 == "auto" else m0
    if resolved == "gradient" and not can_use_gradient:
        resolved = "kernel"

    expected_value: float | None = None
    pred_ev = _predict_np(X_ev)
    shap_values: np.ndarray
    note: str | None = None

    if resolved == "gradient":
        import torch
        import torch.nn as nn

        class _TorchWrapper(nn.Module):
            def __init__(
                self,
                base_model: Any,
                p_exp: int,
                k_conf: int,
                add_linear_head: bool,
                linear_intercept: float,
                linear_coef: np.ndarray,
            ):
                super().__init__()
                self.base_model = base_model
                self.p_exp = int(p_exp)
                self.k_conf = int(k_conf)
                self.add_linear_head = bool(add_linear_head)
                self.register_buffer("lin_coef", torch.as_tensor(np.asarray(linear_coef, dtype=np.float32).reshape(-1)))
                self.register_buffer("lin_intercept", torch.as_tensor(float(linear_intercept), dtype=torch.float32))

            def forward(self, feats: torch.Tensor) -> torch.Tensor:
                x = feats[:, : self.p_exp]
                c = None if self.k_conf == 0 else feats[:, self.p_exp : self.p_exp + self.k_conf]
                y = self.base_model(x, c)
                if self.add_linear_head:
                    y = y + (feats @ self.lin_coef) + self.lin_intercept
                return y.reshape(-1, 1)

        old_training = bool(model.training)
        model.to("cpu")
        model.eval()
        wrapper = _TorchWrapper(
            base_model=model,
            p_exp=p,
            k_conf=k,
            add_linear_head=bool(deepmix_linear_head),
            linear_intercept=float(ols.intercept),
            linear_coef=np.asarray(ols.coef, dtype=float),
        ).to("cpu")
        wrapper.eval()
        bg_t = torch.as_tensor(X_bg, dtype=torch.float32)
        ev_t = torch.as_tensor(X_ev, dtype=torch.float32)
        explainer = shap.GradientExplainer(wrapper, bg_t)
        sv = explainer.shap_values(ev_t)
        if isinstance(sv, list):
            sv = sv[0]
        shap_values = np.asarray(sv, dtype=float)
        if shap_values.ndim == 3 and shap_values.shape[-1] == 1:
            shap_values = shap_values[..., 0]
        if hasattr(explainer, "expected_value"):
            ev0 = getattr(explainer, "expected_value")
            if isinstance(ev0, (list, tuple, np.ndarray)):
                expected_value = float(np.asarray(ev0, dtype=float).reshape(-1)[0])
            else:
                expected_value = float(ev0)
        if old_training:
            model.train()
        else:
            model.eval()
    else:
        explainer = shap.KernelExplainer(_predict_np, X_bg)
        ns = "auto" if int(kernel_nsamples) <= 0 else int(kernel_nsamples)
        sv = explainer.shap_values(X_ev, nsamples=ns)
        if isinstance(sv, list):
            sv = sv[0]
        shap_values = np.asarray(sv, dtype=float)
        ev0 = getattr(explainer, "expected_value", None)
        if ev0 is not None:
            if isinstance(ev0, (list, tuple, np.ndarray)):
                expected_value = float(np.asarray(ev0, dtype=float).reshape(-1)[0])
            else:
                expected_value = float(ev0)
        if m0 == "gradient" and not can_use_gradient:
            note = "Gradient SHAP requested but tokenizer is non-differentiable; used Kernel SHAP."

    if shap_values.ndim != 2 or shap_values.shape[1] != len(feature_names):
        return {
            "enabled": False,
            "error": f"Unexpected SHAP shape: {tuple(shap_values.shape)} for {len(feature_names)} features",
            "method": resolved,
        }

    mean_abs = np.mean(np.abs(shap_values), axis=0)
    rows = [
        {"feature": str(feature_names[i]), "mean_abs_shap": float(mean_abs[i])}
        for i in range(len(feature_names))
    ]
    rows = sorted(rows, key=lambda r: -r["mean_abs_shap"])

    exp_abs = mean_abs[:p]
    exp_sum = float(np.sum(exp_abs))
    exp_rows = [
        {
            "exposure": str(exposures[i]),
            "mean_abs_shap": float(exp_abs[i]),
            "share_pct": (0.0 if exp_sum <= 0.0 else 100.0 * float(exp_abs[i]) / exp_sum),
        }
        for i in range(p)
    ]
    exp_rows = sorted(exp_rows, key=lambda r: -r["mean_abs_shap"])

    conf_rows: list[dict[str, Any]] = []
    if k > 0:
        conf_abs = mean_abs[p : p + k]
        for j in range(k):
            conf_rows.append({"confounder": str(confounders[j]), "mean_abs_shap": float(conf_abs[j])})
        conf_rows = sorted(conf_rows, key=lambda r: -r["mean_abs_shap"])

    # Additivity check summary on sampled rows.
    add_rows = []
    if expected_value is not None:
        sum_sv = np.sum(shap_values, axis=1)
        for i in range(min(10, shap_values.shape[0])):
            recon = float(expected_value + sum_sv[i])
            add_rows.append(
                {
                    "y_true": float(y_ev[i]),
                    "y_pred": float(pred_ev[i]),
                    "base_plus_shap": recon,
                    "recon_error_abs": float(abs(pred_ev[i] - recon)),
                }
            )

    return {
        "enabled": True,
        "method": str(resolved),
        "n_background": int(X_bg.shape[0]),
        "n_eval": int(X_ev.shape[0]),
        "feature_names": [str(x) for x in feature_names],
        "global_mean_abs": rows,
        "exposure_mean_abs": exp_rows,
        "confounder_mean_abs": conf_rows,
        "expected_value": (None if expected_value is None else float(expected_value)),
        "summary_first10": add_rows,
        **({"note": str(note)} if note else {}),
    }
