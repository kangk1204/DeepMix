from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..baselines.ols import fit_ols
from ..baselines.qgcomp import fit_qgcomp
from ..baselines.wqs import fit_wqs
from ..fit.external_baselines import (
    _fit_predict_bart_r,
    _fit_predict_bkmr_r,
    _fit_predict_qgcomp_r,
    _fit_predict_wqs_r,
)
from ..models.imn_regressor import (
    DeepMixRegressor,
    TrainConfig,
    _resolve_device,
    train_deepmix_early_stopping,
)
from ..models.mixture_transformer import EMTRegressor


def _toeplitz_cov(p: int, rho: float) -> np.ndarray:
    idx = np.arange(int(p), dtype=float)
    d = np.abs(idx[:, None] - idx[None, :])
    return np.asarray(float(rho) ** d, dtype=float)


def _mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    return float(np.mean((yt - yp) ** 2))


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    den = float(np.sum((yt - float(np.mean(yt))) ** 2))
    if den <= 0.0:
        return float("nan")
    return float(1.0 - (np.sum((yt - yp) ** 2) / den))


def _selection_metrics(
    *,
    importance: np.ndarray | None,
    active_set: set[int],
    threshold_share: float = 0.05,
) -> dict[str, float] | None:
    if importance is None:
        return None
    imp = np.abs(np.asarray(importance, dtype=float).reshape(-1))
    p = int(imp.shape[0])
    if p <= 0:
        return None
    s = float(np.sum(imp))
    if s <= 0.0 or not np.isfinite(s):
        selected: set[int] = set()
    else:
        share = imp / s
        cutoff = max(float(threshold_share), 1.0 / float(max(1, p)))
        selected = set(int(i) for i in range(p) if float(share[i]) >= float(cutoff))

    active = set(int(i) for i in active_set)
    inactive = set(range(p)) - active
    tp = len(selected & active)
    fp = len(selected & inactive)
    fn = len(active - selected)
    tn = len(inactive - selected)
    sensitivity = float(tp / max(1, tp + fn))
    specificity = float(tn / max(1, tn + fp))
    precision = float(tp / max(1, tp + fp))
    fdr = float(fp / max(1, tp + fp))
    return {
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "fdr": fdr,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "n_selected": float(len(selected)),
    }


def _surface_metrics(*, h_true: np.ndarray, h_hat: np.ndarray | None) -> dict[str, float] | None:
    if h_hat is None:
        return None
    x = np.asarray(h_true, dtype=float).reshape(-1)
    y = np.asarray(h_hat, dtype=float).reshape(-1)
    if x.shape[0] != y.shape[0] or x.shape[0] < 2:
        return None
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    xc = x - x_mean
    yc = y - y_mean
    var_x = float(np.sum(xc**2))
    if var_x <= 1e-12:
        slope = float("nan")
        intercept = float("nan")
    else:
        slope = float(np.sum(xc * yc) / var_x)
        intercept = float(y_mean - slope * x_mean)
    y_fit = (
        np.asarray(intercept + slope * x, dtype=float)
        if np.isfinite(intercept) and np.isfinite(slope)
        else np.full_like(y, np.nan, dtype=float)
    )
    r2 = _r2(y, y_fit) if np.all(np.isfinite(y_fit)) else float("nan")
    return {"intercept": float(intercept), "slope": float(slope), "r2": float(r2)}


def _joint_effect_metrics(
    *,
    y_base: np.ndarray | None,
    y_shift: np.ndarray | None,
    true_psi: float,
) -> dict[str, float] | None:
    if y_base is None or y_shift is None:
        return None
    d = np.asarray(y_shift, dtype=float).reshape(-1) - np.asarray(y_base, dtype=float).reshape(-1)
    if d.shape[0] < 2:
        return None
    psi_hat = float(np.mean(d))
    se = float(np.std(d, ddof=1) / np.sqrt(float(d.shape[0])))
    ci_lo = float(psi_hat - 1.96 * se)
    ci_hi = float(psi_hat + 1.96 * se)
    return {
        "psi_true": float(true_psi),
        "psi_hat": float(psi_hat),
        "bias": float(psi_hat - float(true_psi)),
        "squared_error": float((psi_hat - float(true_psi)) ** 2),
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "ci95_covers_true": float(1.0 if (ci_lo <= float(true_psi) <= ci_hi) else 0.0),
        "reject_zero": float(1.0 if (ci_lo > 0.0 or ci_hi < 0.0) else 0.0),
    }


def _safe_mean(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=float)
    if arr.size == 0:
        return float("nan")
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.mean(arr))


def _safe_std(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=float)
    if arr.size == 0:
        return float("nan")
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.std(arr))


def _kfold_indices(n: int, *, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    if int(n) <= 1:
        raise ValueError("n must be > 1 for k-fold split")
    k = max(2, min(int(n_folds), int(n)))
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(int(n))
    folds = np.array_split(perm, k)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(k):
        va = np.asarray(folds[i], dtype=int)
        tr_parts = [np.asarray(folds[j], dtype=int) for j in range(k) if j != i]
        tr = np.concatenate(tr_parts) if tr_parts else np.array([], dtype=int)
        if tr.size == 0 or va.size == 0:
            continue
        out.append((tr.astype(int), va.astype(int)))
    if not out:
        raise RuntimeError("Failed to construct non-empty k-fold split")
    return out


def _ridge_fit(
    *,
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
) -> tuple[float, np.ndarray]:
    x = np.asarray(X, dtype=float)
    yy = np.asarray(y, dtype=float).reshape(-1)
    if x.ndim != 2 or x.shape[0] != yy.shape[0]:
        raise ValueError("ridge fit X/y shape mismatch")
    n, k = x.shape
    z = np.concatenate([np.ones((n, 1), dtype=float), x], axis=1)
    lhs = z.T @ z
    reg = np.eye(k + 1, dtype=float)
    reg[0, 0] = 0.0
    lhs = lhs + float(alpha) * reg
    rhs = z.T @ yy
    try:
        coef = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        coef = np.linalg.pinv(lhs) @ rhs
    return float(coef[0]), np.asarray(coef[1:], dtype=float).reshape(-1)


def _ridge_predict(*, X: np.ndarray, intercept: float, beta: np.ndarray) -> np.ndarray:
    x = np.asarray(X, dtype=float)
    b = np.asarray(beta, dtype=float).reshape(-1)
    if x.ndim != 2 or x.shape[1] != b.shape[0]:
        raise ValueError("ridge predict X/beta shape mismatch")
    return np.asarray(float(intercept) + x @ b, dtype=float).reshape(-1)


def _normalize_importance(imp: np.ndarray, p: int) -> np.ndarray:
    v = np.asarray(imp, dtype=float).reshape(-1)
    if v.shape[0] < int(p):
        out = np.zeros((int(p),), dtype=float)
        out[: v.shape[0]] = np.abs(v)
        v = out
    else:
        v = np.abs(v[: int(p)])
    s = float(np.sum(v))
    if s <= 0.0 or not np.isfinite(s):
        return np.zeros((int(p),), dtype=float)
    return (v / s).astype(float)


def _simulate_scenario(
    *,
    scenario: str,
    n: int,
    p: int,
    k: int,
    rho: float,
    noise_sd: float,
    test_frac: float,
    seed: int,
    counteracting_effects: bool,
) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    cov = _toeplitz_cov(int(p), float(rho))
    z = rng.multivariate_normal(mean=np.zeros(int(p), dtype=float), cov=cov, size=int(n))
    c = rng.normal(size=(int(n), int(k))) if int(k) > 0 else np.zeros((int(n), 0), dtype=float)
    a_conf = rng.uniform(-0.35, 0.35, size=(int(k), int(p))) if int(k) > 0 else np.zeros((0, int(p)), dtype=float)
    x = z + (c @ a_conf if int(k) > 0 else 0.0)
    x = (x - np.mean(x, axis=0, keepdims=True)) / (np.std(x, axis=0, keepdims=True) + 1e-12)

    s = str(scenario).strip().upper()
    if s not in {"LM", "LMI", "NM", "NMI"}:
        raise ValueError(f"Unsupported scenario: {scenario}")

    n_active = int(max(2, min(int(p), int(round(max(2.0, float(p) * 0.3))))))
    active_idx = np.sort(rng.choice(np.arange(int(p)), size=n_active, replace=False)).astype(int)
    beta_lin = np.zeros((int(p),), dtype=float)
    beta_quad = np.zeros((int(p),), dtype=float)
    pair_idx: list[tuple[int, int]] = []
    pair_theta: list[float] = []

    if s in {"LM", "LMI"}:
        beta_lin[active_idx] = rng.uniform(0.2, 0.7, size=n_active)
        if bool(counteracting_effects):
            signs = np.ones((n_active,), dtype=float)
            signs[::2] = -1.0
            rng.shuffle(signs)
            beta_lin[active_idx] = beta_lin[active_idx] * signs
    if s in {"NM", "NMI"}:
        beta_lin[active_idx] = rng.uniform(-0.2, 0.5, size=n_active)
        beta_quad[active_idx] = rng.uniform(0.15, 0.45, size=n_active)
    if s in {"LMI", "NMI"}:
        pairs_all = [(int(i), int(j)) for i in active_idx for j in active_idx if int(i) < int(j)]
        n_pairs = int(min(3, len(pairs_all)))
        if n_pairs > 0:
            sel = rng.choice(np.arange(len(pairs_all)), size=n_pairs, replace=False)
            pair_idx = [pairs_all[int(i)] for i in sel]
            pair_theta = [float(v) for v in rng.uniform(0.25, 0.6, size=n_pairs)]

    gamma = rng.uniform(-0.8, 0.8, size=int(k)) if int(k) > 0 else np.zeros((0,), dtype=float)

    def _h_fn(xx: np.ndarray) -> np.ndarray:
        xx2 = np.asarray(xx, dtype=float)
        h = xx2 @ beta_lin
        if np.any(beta_quad != 0.0):
            h = h + (xx2**2 - 1.0) @ beta_quad
        if pair_idx:
            inter = np.zeros((xx2.shape[0],), dtype=float)
            for (i, j), t in zip(pair_idx, pair_theta, strict=True):
                inter += float(t) * xx2[:, int(i)] * xx2[:, int(j)]
            h = h + inter
        return np.asarray(h, dtype=float)

    h = _h_fn(x)
    y = h + (c @ gamma if int(k) > 0 else 0.0) + rng.normal(scale=float(noise_sd), size=int(n))

    n_test = int(round(float(test_frac) * float(n)))
    n_test = max(1, min(int(n) - 1, n_test))
    perm = rng.permutation(int(n))
    te = perm[:n_test]
    tr = perm[n_test:]

    active_from_pairs = set()
    for i, j in pair_idx:
        active_from_pairs.add(int(i))
        active_from_pairs.add(int(j))
    active_set = set(int(i) for i in active_idx) | active_from_pairs

    x_te = x[te]
    h_te = _h_fn(x_te)
    h_te_shift = _h_fn(x_te + 1.0)
    true_psi = float(np.mean(h_te_shift - h_te))

    return {
        "train": {"X": x[tr], "C": c[tr], "y": y[tr]},
        "test": {"X": x[te], "C": c[te], "y": y[te]},
        "truth": {
            "scenario": s,
            "active_set": sorted(int(i) for i in active_set),
            "beta_linear": beta_lin.astype(float).tolist(),
            "beta_quadratic": beta_quad.astype(float).tolist(),
            "interaction_pairs": [[int(i), int(j)] for i, j in pair_idx],
            "interaction_theta": [float(v) for v in pair_theta],
            "beta_confounders": gamma.astype(float).tolist(),
            "h_test": h_te.astype(float),
            "true_psi_delta1": float(true_psi),
        },
    }


def _build_deepmix_model(
    *,
    arch: str,
    p: int,
    k: int,
    hidden_dim: int,
) -> Any:
    a = str(arch).strip().lower()
    if a == "imn":
        return DeepMixRegressor(
            p=int(p),
            k=int(k),
            hidden_dim=int(hidden_dim),
            exposure_dropout=0.1,
            interactions=True,
        )
    if a == "emt":
        n_heads = 4
        d_model = int(hidden_dim)
        if d_model % n_heads != 0:
            d_model = n_heads * max(1, int(round(float(d_model) / float(n_heads))))
        return EMTRegressor(
            p=int(p),
            k=int(k),
            d_model=int(d_model),
            n_heads=int(n_heads),
            n_layers=2,
            ff_mult=2.0,
            dropout=0.1,
            token_bin_count=1,
            use_vsn=True,
            vsn_hidden=min(64, int(d_model)),
            interactions=True,
            drop_path_rate=0.03,
            layer_scale_init=0.2,
        )
    raise ValueError(f"Unsupported deepmix arch: {arch}")


def _deepmix_candidate_arches(arch: str) -> list[str]:
    a = str(arch).strip().lower()
    if a in ("auto", "auto_dual", "dual", "auto_best"):
        return ["imn", "emt"]
    if a in ("imn", "emt"):
        return [a]
    raise ValueError(f"Unsupported deepmix arch: {arch}")


def _deepmix_importance(
    *,
    model: Any,
    X: np.ndarray,
    C: np.ndarray | None,
    device: str,
) -> np.ndarray:
    import torch

    dev = str(_resolve_device(str(device)))
    if dev == "mps":
        dev = "cpu"
    model.to(dev)
    model.eval()
    x_t = torch.as_tensor(np.asarray(X, dtype=np.float32), device=dev)
    x_t.requires_grad_(True)
    c_t = None if C is None else torch.as_tensor(np.asarray(C, dtype=np.float32), device=dev)
    y = model(x_t, c_t)
    g = torch.autograd.grad(y.sum(), x_t, retain_graph=False, create_graph=False)[0]
    return g.abs().mean(dim=0).detach().cpu().numpy().astype(float)


def _collect_model_metrics(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    h_true: np.ndarray,
    h_hat: np.ndarray | None,
    y_base_for_shift: np.ndarray | None,
    y_shift_for_shift: np.ndarray | None,
    importance: np.ndarray | None,
    active_set: set[int],
    true_psi: float,
    train_time_sec: float,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "prediction": {
            "mse": float(_mse(y_true, y_pred)),
            "r2": float(_r2(y_true, y_pred)),
        },
        "computation": {"train_time_sec": float(train_time_sec)},
    }
    sel = _selection_metrics(importance=importance, active_set=active_set)
    if sel is not None:
        out["selection"] = sel
    surf = _surface_metrics(h_true=h_true, h_hat=h_hat)
    if surf is not None:
        out["surface"] = surf
    joint = _joint_effect_metrics(y_base=y_base_for_shift, y_shift=y_shift_for_shift, true_psi=float(true_psi))
    if joint is not None:
        out["joint_effect"] = joint
    return out


def _run_super_learner_proxy(
    *,
    Xtr: np.ndarray,
    Ctr: np.ndarray | None,
    ytr: np.ndarray,
    Xte: np.ndarray,
    Cte: np.ndarray | None,
    Xte_zero: np.ndarray,
    Xte_shift: np.ndarray,
    q_bins: int,
    seed: int,
    include_elastic_net: bool,
    folds: int,
    alpha: float,
) -> dict[str, Any]:
    xtr = np.asarray(Xtr, dtype=float)
    xte = np.asarray(Xte, dtype=float)
    xte0 = np.asarray(Xte_zero, dtype=float)
    xte1 = np.asarray(Xte_shift, dtype=float)
    y = np.asarray(ytr, dtype=float).reshape(-1)
    ctr = None if Ctr is None else np.asarray(Ctr, dtype=float)
    cte = None if Cte is None else np.asarray(Cte, dtype=float)
    if xtr.shape[0] != y.shape[0]:
        raise ValueError("super learner: Xtr/ytr size mismatch")
    if (ctr is None) != (cte is None):
        raise ValueError("super learner: Ctr/Cte must both be None or both provided")
    n_tr = int(xtr.shape[0])
    n_te = int(xte.shape[0])
    p = int(xtr.shape[1])

    have_en = bool(include_elastic_net)
    if have_en:
        try:
            from sklearn.linear_model import ElasticNetCV  # noqa: F401
        except ModuleNotFoundError:
            have_en = False

    base_names = ["ols", "qgcomp", "wqs"] + (["elastic_net"] if have_en else [])
    m = int(len(base_names))
    oof = np.full((n_tr, m), np.nan, dtype=float)
    te_fold = np.zeros((int(max(2, folds)), n_te, m), dtype=float)
    te0_fold = np.zeros((int(max(2, folds)), n_te, m), dtype=float)
    te1_fold = np.zeros((int(max(2, folds)), n_te, m), dtype=float)
    fold_used = 0

    def _fit_base_predict(
        *,
        name: str,
        xtr_in: np.ndarray,
        ctr_in: np.ndarray | None,
        ytr_in: np.ndarray,
        xnew: np.ndarray,
        cnew: np.ndarray | None,
        base_seed: int,
    ) -> np.ndarray:
        if name == "ols":
            ftr = xtr_in if ctr_in is None else np.concatenate([xtr_in, ctr_in], axis=1)
            fnw = xnew if cnew is None else np.concatenate([xnew, cnew], axis=1)
            mod = fit_ols(ftr, ytr_in)
            return np.asarray(mod.predict(fnw), dtype=float).reshape(-1)
        if name == "qgcomp":
            mod = fit_qgcomp(X_train=xtr_in, C_train=ctr_in, y_train=ytr_in, q=int(q_bins))
            return np.asarray(mod.predict(xnew, cnew), dtype=float).reshape(-1)
        if name == "wqs":
            mod = fit_wqs(X_train=xtr_in, C_train=ctr_in, y_train=ytr_in, q=int(q_bins), direction="auto")
            return np.asarray(mod.predict(xnew, cnew), dtype=float).reshape(-1)
        if name == "elastic_net":
            from sklearn.linear_model import ElasticNetCV

            ftr = xtr_in if ctr_in is None else np.concatenate([xtr_in, ctr_in], axis=1)
            fnw = xnew if cnew is None else np.concatenate([xnew, cnew], axis=1)
            mod = ElasticNetCV(
                l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
                alphas=None,
                cv=5,
                random_state=int(base_seed),
                max_iter=5000,
            )
            mod.fit(ftr, ytr_in)
            return np.asarray(mod.predict(fnw), dtype=float).reshape(-1)
        raise ValueError(f"Unsupported base model for super learner: {name}")

    fold_idx = _kfold_indices(n_tr, n_folds=int(folds), seed=int(seed) + 7123)
    for fi, (trf, vaf) in enumerate(fold_idx):
        xtr_f = xtr[trf]
        ytr_f = y[trf]
        ctr_f = None if ctr is None else ctr[trf]
        xva_f = xtr[vaf]
        cva_f = None if ctr is None else ctr[vaf]
        for j, nm in enumerate(base_names):
            pred_va = _fit_base_predict(
                name=nm,
                xtr_in=xtr_f,
                ctr_in=ctr_f,
                ytr_in=ytr_f,
                xnew=xva_f,
                cnew=cva_f,
                base_seed=int(seed) + 9100 + int(fi) * 37 + int(j),
            )
            pred_te = _fit_base_predict(
                name=nm,
                xtr_in=xtr_f,
                ctr_in=ctr_f,
                ytr_in=ytr_f,
                xnew=xte,
                cnew=cte,
                base_seed=int(seed) + 9200 + int(fi) * 37 + int(j),
            )
            pred_te0 = _fit_base_predict(
                name=nm,
                xtr_in=xtr_f,
                ctr_in=ctr_f,
                ytr_in=ytr_f,
                xnew=xte0,
                cnew=cte,
                base_seed=int(seed) + 9300 + int(fi) * 37 + int(j),
            )
            pred_te1 = _fit_base_predict(
                name=nm,
                xtr_in=xtr_f,
                ctr_in=ctr_f,
                ytr_in=ytr_f,
                xnew=xte1,
                cnew=cte,
                base_seed=int(seed) + 9400 + int(fi) * 37 + int(j),
            )
            oof[vaf, j] = pred_va
            te_fold[fold_used, :, j] = pred_te
            te0_fold[fold_used, :, j] = pred_te0
            te1_fold[fold_used, :, j] = pred_te1
        fold_used += 1

    if np.isnan(oof).any():
        raise RuntimeError("super learner OOF contains NaN")
    x_te_meta = np.mean(te_fold[:fold_used], axis=0)
    x_te0_meta = np.mean(te0_fold[:fold_used], axis=0)
    x_te1_meta = np.mean(te1_fold[:fold_used], axis=0)
    b0, bb = _ridge_fit(X=oof, y=y, alpha=float(alpha))
    yhat_te = _ridge_predict(X=x_te_meta, intercept=b0, beta=bb)
    yhat_te0 = _ridge_predict(X=x_te0_meta, intercept=b0, beta=bb)
    yhat_te1 = _ridge_predict(X=x_te1_meta, intercept=b0, beta=bb)

    full_importances: dict[str, np.ndarray] = {}
    for nm in base_names:
        if nm == "ols":
            ftr = xtr if ctr is None else np.concatenate([xtr, ctr], axis=1)
            mod = fit_ols(ftr, y)
            full_importances[nm] = np.asarray(mod.coef[:p], dtype=float)
        elif nm == "qgcomp":
            mod = fit_qgcomp(X_train=xtr, C_train=ctr, y_train=y, q=int(q_bins))
            full_importances[nm] = np.asarray(mod.beta_exposures, dtype=float)
        elif nm == "wqs":
            mod = fit_wqs(X_train=xtr, C_train=ctr, y_train=y, q=int(q_bins), direction="auto")
            full_importances[nm] = np.asarray(mod.beta_exposures, dtype=float)
        elif nm == "elastic_net":
            from sklearn.linear_model import ElasticNetCV

            ftr = xtr if ctr is None else np.concatenate([xtr, ctr], axis=1)
            mod = ElasticNetCV(
                l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
                alphas=None,
                cv=5,
                random_state=int(seed) + 9701,
                max_iter=5000,
            )
            mod.fit(ftr, y)
            coef = np.asarray(mod.coef_, dtype=float).reshape(-1)
            full_importances[nm] = coef[:p] if coef.shape[0] >= p else np.zeros((p,), dtype=float)

    combo_imp = np.zeros((p,), dtype=float)
    for j, nm in enumerate(base_names):
        w = abs(float(bb[j]))
        if w <= 0.0:
            continue
        combo_imp += float(w) * _normalize_importance(full_importances[nm], p)
    s_imp = float(np.sum(combo_imp))
    if s_imp > 0.0:
        combo_imp = combo_imp / s_imp

    return {
        "yhat_test": np.asarray(yhat_te, dtype=float),
        "yhat_test_zero": np.asarray(yhat_te0, dtype=float),
        "yhat_test_shift": np.asarray(yhat_te1, dtype=float),
        "importance": np.asarray(combo_imp, dtype=float),
        "meta": {
            "base_models": [str(x) for x in base_names],
            "meta_intercept": float(b0),
            "meta_coef": {str(base_names[j]): float(bb[j]) for j in range(len(base_names))},
            "folds_effective": int(fold_used),
        },
    }


def run_mixture_benchmark(
    *,
    scenarios: list[str] | None = None,
    n_values: list[int] | None = None,
    p_values: list[int] | None = None,
    rho_values: list[float] | None = None,
    n_replications: int = 20,
    k: int = 3,
    noise_sd: float = 1.0,
    test_frac: float = 0.2,
    counteracting_effects: bool = False,
    q_bins: int = 4,
    qgcomp_backend: str = "simplified",
    qgcomp_rscript_bin: str = "Rscript",
    wqs_backend: str = "simplified",
    wqs_official_b: int = 100,
    wqs_official_validation: float = 0.4,
    wqs_official_rh: int = 1,
    wqs_rscript_bin: str = "Rscript",
    deepmix_arch: str = "emt",
    deepmix_epochs: int = 120,
    deepmix_hidden_dim: int = 64,
    deepmix_lr: float = 8e-4,
    deepmix_batch_size: int = 256,
    deepmix_weight_decay: float = 1e-6,
    deepmix_patience: int = 20,
    deepmix_min_delta: float = 0.0,
    deepmix_device: str = "auto",
    include_elastic_net: bool = False,
    include_super_learner: bool = False,
    super_learner_folds: int = 5,
    super_learner_alpha: float = 1.0,
    include_bkmr: bool = False,
    bkmr_iter: int = 300,
    bkmr_train_max_n: int = 800,
    bkmr_sel_start: int | None = None,
    bkmr_sel_step: int = 10,
    bkmr_rscript_bin: str = "Rscript",
    include_bart: bool = False,
    bart_n_trees: int = 200,
    bart_n_skip: int = 200,
    bart_n_post: int = 600,
    bart_keep_every: int = 1,
    bart_rscript_bin: str = "Rscript",
    optional_baseline_fail_fast: bool = False,
    out: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    scenarios_eff = ["LM", "LMI", "NM", "NMI"] if scenarios is None else [str(x).upper() for x in scenarios]
    n_eff = [100, 250, 500, 1000] if n_values is None else [int(x) for x in n_values]
    p_eff = [5, 10, 15, 20] if p_values is None else [int(x) for x in p_values]
    rho_eff = [0.0, 0.3, 0.5, 0.75] if rho_values is None else [float(x) for x in rho_values]
    if int(n_replications) <= 0:
        raise ValueError("n_replications must be > 0")
    if int(k) < 0:
        raise ValueError("k must be >= 0")
    if int(q_bins) < 2:
        raise ValueError("q_bins must be >= 2")
    _ = _deepmix_candidate_arches(str(deepmix_arch))
    if int(deepmix_patience) <= 0:
        raise ValueError("deepmix_patience must be > 0")
    if float(deepmix_min_delta) < 0.0:
        raise ValueError("deepmix_min_delta must be >= 0")
    qg_backend = str(qgcomp_backend).strip().lower()
    if qg_backend not in ("simplified", "official_r"):
        raise ValueError("qgcomp_backend must be one of: simplified, official_r")
    wqs_backend_eff = str(wqs_backend).strip().lower()
    if wqs_backend_eff not in ("simplified", "official_r"):
        raise ValueError("wqs_backend must be one of: simplified, official_r")
    if int(wqs_official_b) <= 0:
        raise ValueError("wqs_official_b must be > 0")
    if not (0.0 < float(wqs_official_validation) < 1.0):
        raise ValueError("wqs_official_validation must be in (0,1)")
    if int(wqs_official_rh) <= 0:
        raise ValueError("wqs_official_rh must be > 0")
    if int(super_learner_folds) < 2:
        raise ValueError("super_learner_folds must be >= 2")
    if float(super_learner_alpha) < 0.0:
        raise ValueError("super_learner_alpha must be >= 0")
    if int(bart_n_trees) <= 0:
        raise ValueError("bart_n_trees must be > 0")
    if int(bart_n_skip) < 0:
        raise ValueError("bart_n_skip must be >= 0")
    if int(bart_n_post) <= 0:
        raise ValueError("bart_n_post must be > 0")
    if int(bart_keep_every) <= 0:
        raise ValueError("bart_keep_every must be > 0")

    have_en = False
    if bool(include_elastic_net):
        try:
            from sklearn.linear_model import ElasticNetCV  # noqa: F401
        except ModuleNotFoundError:
            have_en = False
        else:
            have_en = True

    per_run: list[dict[str, Any]] = []
    optional_method_errors: dict[str, str] = {}
    t0_all = time.perf_counter()

    for sc in scenarios_eff:
        for n in n_eff:
            for p in p_eff:
                for rho in rho_eff:
                    for rep in range(int(n_replications)):
                        seed = int(rep) + 10007 * int(n) + 131 * int(p) + int(round(100 * float(rho)))
                        if verbose:
                            print(
                                f"[mixture-benchmark] scenario={sc} n={n} p={p} rho={rho} rep={rep+1}/{n_replications}"
                            )
                        sim = _simulate_scenario(
                            scenario=str(sc),
                            n=int(n),
                            p=int(p),
                            k=int(k),
                            rho=float(rho),
                            noise_sd=float(noise_sd),
                            test_frac=float(test_frac),
                            seed=int(seed),
                            counteracting_effects=bool(counteracting_effects),
                        )
                        xtr = np.asarray(sim["train"]["X"], dtype=float)
                        ctr = np.asarray(sim["train"]["C"], dtype=float) if int(k) > 0 else None
                        ytr = np.asarray(sim["train"]["y"], dtype=float).reshape(-1)
                        xte = np.asarray(sim["test"]["X"], dtype=float)
                        cte = np.asarray(sim["test"]["C"], dtype=float) if int(k) > 0 else None
                        yte = np.asarray(sim["test"]["y"], dtype=float).reshape(-1)
                        h_true = np.asarray(sim["truth"]["h_test"], dtype=float).reshape(-1)
                        true_psi = float(sim["truth"]["true_psi_delta1"])
                        active_set = set(int(i) for i in sim["truth"]["active_set"])
                        n_te = int(xte.shape[0])
                        xte_zero = np.zeros_like(xte)
                        xte_shift = xte + 1.0
                        xte_stack = np.concatenate([xte, xte_zero, xte_shift], axis=0)
                        cte_stack = (
                            None
                            if cte is None
                            else np.concatenate([cte, cte, cte], axis=0)
                        )

                        feats_tr = xtr if ctr is None else np.concatenate([xtr, ctr], axis=1)
                        feats_te = xte if cte is None else np.concatenate([xte, cte], axis=1)
                        feats_te_zero = (
                            np.zeros_like(xte)
                            if cte is None
                            else np.concatenate([np.zeros_like(xte), cte], axis=1)
                        )
                        feats_te_shift = (
                            xte + 1.0
                            if cte is None
                            else np.concatenate([xte + 1.0, cte], axis=1)
                        )

                        models: dict[str, Any] = {}

                        t0 = time.perf_counter()
                        ols = fit_ols(feats_tr, ytr)
                        t_ols = time.perf_counter() - t0
                        yhat_ols = ols.predict(feats_te).astype(float)
                        hhat_ols = (
                            ols.predict(feats_te).astype(float)
                            - ols.predict(feats_te_zero).astype(float)
                        )
                        yshift_ols = ols.predict(feats_te_shift).astype(float)
                        models["ols"] = _collect_model_metrics(
                            y_true=yte,
                            y_pred=yhat_ols,
                            h_true=h_true,
                            h_hat=hhat_ols,
                            y_base_for_shift=yhat_ols,
                            y_shift_for_shift=yshift_ols,
                            importance=np.asarray(ols.coef[: int(p)], dtype=float),
                            active_set=active_set,
                            true_psi=true_psi,
                            train_time_sec=float(t_ols),
                        )

                        if qg_backend == "official_r":
                            t0 = time.perf_counter()
                            try:
                                qg_off = _fit_predict_qgcomp_r(
                                    Xtr=xtr,
                                    ytr=ytr,
                                    Xte=xte_stack,
                                    Ctr=ctr,
                                    Cte=cte_stack,
                                    q_bins=int(q_bins),
                                    seed=int(seed),
                                    rscript_bin=str(qgcomp_rscript_bin),
                                    sample_weight_train=None,
                                )
                            except Exception as e:
                                raise RuntimeError(
                                    f"qgcomp official_r failed at scenario={sc}, n={n}, p={p}, rho={rho}, rep={rep}: {e}"
                                ) from e
                            t_qg = time.perf_counter() - t0
                            pred_qg = np.asarray(qg_off["pred_test"], dtype=float).reshape(-1)
                            yhat_qg = pred_qg[:n_te]
                            yhat_qg_zero = pred_qg[n_te : (2 * n_te)]
                            yshift_qg = pred_qg[(2 * n_te) :]
                            hhat_qg = yhat_qg - yhat_qg_zero
                            imp_qg = np.asarray(qg_off.get("beta_exposures", np.zeros((int(p),), dtype=float)), dtype=float)
                        else:
                            t0 = time.perf_counter()
                            qg = fit_qgcomp(X_train=xtr, C_train=ctr, y_train=ytr, q=int(q_bins))
                            t_qg = time.perf_counter() - t0
                            yhat_qg = qg.predict(xte, cte).astype(float)
                            hhat_qg = qg.predict(xte, cte).astype(float) - qg.predict(xte_zero, cte).astype(float)
                            yshift_qg = qg.predict(xte_shift, cte).astype(float)
                            imp_qg = np.asarray(qg.beta_exposures, dtype=float)
                        models["qgcomp"] = _collect_model_metrics(
                            y_true=yte,
                            y_pred=yhat_qg,
                            h_true=h_true,
                            h_hat=hhat_qg,
                            y_base_for_shift=yhat_qg,
                            y_shift_for_shift=yshift_qg,
                            importance=imp_qg,
                            active_set=active_set,
                            true_psi=true_psi,
                            train_time_sec=float(t_qg),
                        )

                        if wqs_backend_eff == "official_r":
                            # Infer direction once with the lightweight simplified WQS fit,
                            # then run the official gWQS model in that direction.
                            t0 = time.perf_counter()
                            wqs_dir_ref = fit_wqs(
                                X_train=xtr,
                                C_train=ctr,
                                y_train=ytr,
                                q=int(q_bins),
                                direction="auto",
                            )
                            dir_use = str(wqs_dir_ref.direction).strip().lower()
                            if dir_use not in ("positive", "negative"):
                                dir_use = "positive"
                            try:
                                wqs_off = _fit_predict_wqs_r(
                                    Xtr=xtr,
                                    ytr=ytr,
                                    Xte=xte_stack,
                                    Ctr=ctr,
                                    Cte=cte_stack,
                                    q_bins=int(q_bins),
                                    direction=dir_use,
                                    b_iter=int(wqs_official_b),
                                    validation_frac=float(wqs_official_validation),
                                    rh=int(wqs_official_rh),
                                    seed=int(seed),
                                    rscript_bin=str(wqs_rscript_bin),
                                    sample_weight_train=None,
                                )
                            except Exception as e:
                                raise RuntimeError(
                                    f"WQS official_r failed at scenario={sc}, n={n}, p={p}, rho={rho}, rep={rep}: {e}"
                                ) from e
                            t_wqs = time.perf_counter() - t0
                            pred_wqs = np.asarray(wqs_off["pred_test"], dtype=float).reshape(-1)
                            yhat_wqs = pred_wqs[:n_te]
                            yhat_wqs_zero = pred_wqs[n_te : (2 * n_te)]
                            yshift_wqs = pred_wqs[(2 * n_te) :]
                            hhat_wqs = yhat_wqs - yhat_wqs_zero
                            imp_wqs = np.asarray(
                                wqs_off.get("beta_exposures", wqs_off.get("weights", np.zeros((int(p),), dtype=float))),
                                dtype=float,
                            )
                        else:
                            t0 = time.perf_counter()
                            wqs = fit_wqs(X_train=xtr, C_train=ctr, y_train=ytr, q=int(q_bins), direction="auto")
                            t_wqs = time.perf_counter() - t0
                            yhat_wqs = wqs.predict(xte, cte).astype(float)
                            hhat_wqs = wqs.predict(xte, cte).astype(float) - wqs.predict(xte_zero, cte).astype(float)
                            yshift_wqs = wqs.predict(xte_shift, cte).astype(float)
                            imp_wqs = np.asarray(wqs.beta_exposures, dtype=float)
                        models["wqs"] = _collect_model_metrics(
                            y_true=yte,
                            y_pred=yhat_wqs,
                            h_true=h_true,
                            h_hat=hhat_wqs,
                            y_base_for_shift=yhat_wqs,
                            y_shift_for_shift=yshift_wqs,
                            importance=imp_wqs,
                            active_set=active_set,
                            true_psi=true_psi,
                            train_time_sec=float(t_wqs),
                        )

                        dm_arches = _deepmix_candidate_arches(str(deepmix_arch))
                        n_tr = int(xtr.shape[0])
                        n_val = max(1, min(n_tr - 1, int(round(0.15 * float(n_tr)))))
                        rng_split = np.random.default_rng(int(seed) + 8083)
                        perm_tr = rng_split.permutation(n_tr)
                        vi = perm_tr[:n_val]
                        ti = perm_tr[n_val:]
                        cfg = TrainConfig(
                            epochs=int(deepmix_epochs),
                            lr=float(deepmix_lr),
                            batch_size=int(deepmix_batch_size),
                            weight_decay=float(deepmix_weight_decay),
                            seed=int(seed),
                            device=str(deepmix_device),
                            ema_decay=0.997,
                        )
                        dm_best_model: Any | None = None
                        dm_best_metric = float("inf")
                        dm_best_arch = ""
                        dm_time_total = 0.0
                        dm_arch_metrics: dict[str, float] = {}
                        for a_dm in dm_arches:
                            model_dm_i = _build_deepmix_model(
                                arch=str(a_dm),
                                p=int(p),
                                k=int(k),
                                hidden_dim=int(deepmix_hidden_dim),
                            )
                            t0 = time.perf_counter()
                            tr_info = train_deepmix_early_stopping(
                                model_dm_i,
                                X_train=xtr[ti],
                                C_train=(None if ctr is None else ctr[ti]),
                                y_train=ytr[ti],
                                X_val=xtr[vi],
                                C_val=(None if ctr is None else ctr[vi]),
                                y_val=ytr[vi],
                                sample_weight_train=None,
                                sample_weight_val=None,
                                cfg=cfg,
                                patience=int(deepmix_patience),
                                min_delta=float(deepmix_min_delta),
                                verbose=False,
                            )
                            t_i = time.perf_counter() - t0
                            dm_time_total += float(t_i)
                            m_i = float(tr_info.get("best_metric", float("inf")))
                            dm_arch_metrics[str(a_dm)] = float(m_i)
                            if dm_best_model is None or m_i < dm_best_metric:
                                dm_best_model = model_dm_i
                                dm_best_metric = float(m_i)
                                dm_best_arch = str(a_dm)
                        if dm_best_model is None:
                            raise RuntimeError("DeepMix training failed to produce a candidate model")
                        model_dm = dm_best_model
                        t_dm = float(dm_time_total)
                        yhat_dm = np.asarray(model_dm.predict(xte, cte, device=str(deepmix_device)), dtype=float)
                        yhat_dm_zero = np.asarray(
                            model_dm.predict(np.zeros_like(xte), cte, device=str(deepmix_device)),
                            dtype=float,
                        )
                        yhat_dm_shift = np.asarray(
                            model_dm.predict(xte + 1.0, cte, device=str(deepmix_device)),
                            dtype=float,
                        )
                        imp_dm = _deepmix_importance(
                            model=model_dm,
                            X=xte,
                            C=cte,
                            device=str(deepmix_device),
                        )
                        models["deepmix"] = _collect_model_metrics(
                            y_true=yte,
                            y_pred=yhat_dm,
                            h_true=h_true,
                            h_hat=(yhat_dm - yhat_dm_zero),
                            y_base_for_shift=yhat_dm,
                            y_shift_for_shift=yhat_dm_shift,
                            importance=imp_dm,
                            active_set=active_set,
                            true_psi=true_psi,
                            train_time_sec=float(t_dm),
                        )
                        models["deepmix"]["meta"] = {
                            "candidate_arches": [str(x) for x in dm_arches],
                            "selected_arch": str(dm_best_arch),
                            "selected_val_metric": float(dm_best_metric),
                            "candidate_val_metrics": {str(k): float(v) for k, v in dm_arch_metrics.items()},
                        }

                        if bool(have_en):
                            from sklearn.linear_model import ElasticNetCV

                            t0 = time.perf_counter()
                            en = ElasticNetCV(
                                l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
                                alphas=None,
                                cv=5,
                                random_state=int(seed),
                                max_iter=5000,
                            )
                            en.fit(feats_tr, ytr)
                            t_en = time.perf_counter() - t0
                            yhat_en = np.asarray(en.predict(feats_te), dtype=float)
                            hhat_en = np.asarray(en.predict(feats_te), dtype=float) - np.asarray(
                                en.predict(feats_te_zero), dtype=float
                            )
                            yshift_en = np.asarray(en.predict(feats_te_shift), dtype=float)
                            coef_en = np.asarray(en.coef_, dtype=float).reshape(-1)
                            imp_en = coef_en[: int(p)] if coef_en.shape[0] >= int(p) else np.zeros((int(p),), dtype=float)
                            models["elastic_net"] = _collect_model_metrics(
                                y_true=yte,
                                y_pred=yhat_en,
                                h_true=h_true,
                                h_hat=hhat_en,
                                y_base_for_shift=yhat_en,
                                y_shift_for_shift=yshift_en,
                                importance=imp_en,
                                active_set=active_set,
                                true_psi=true_psi,
                                train_time_sec=float(t_en),
                            )

                        if bool(include_super_learner):
                            t0 = time.perf_counter()
                            try:
                                sl = _run_super_learner_proxy(
                                    Xtr=xtr,
                                    Ctr=ctr,
                                    ytr=ytr,
                                    Xte=xte,
                                    Cte=cte,
                                    Xte_zero=np.zeros_like(xte),
                                    Xte_shift=xte + 1.0,
                                    q_bins=int(q_bins),
                                    seed=int(seed),
                                    include_elastic_net=bool(have_en),
                                    folds=int(super_learner_folds),
                                    alpha=float(super_learner_alpha),
                                )
                                t_sl = time.perf_counter() - t0
                                models["super_learner"] = _collect_model_metrics(
                                    y_true=yte,
                                    y_pred=np.asarray(sl["yhat_test"], dtype=float),
                                    h_true=h_true,
                                    h_hat=np.asarray(sl["yhat_test"], dtype=float)
                                    - np.asarray(sl["yhat_test_zero"], dtype=float),
                                    y_base_for_shift=np.asarray(sl["yhat_test"], dtype=float),
                                    y_shift_for_shift=np.asarray(sl["yhat_test_shift"], dtype=float),
                                    importance=np.asarray(sl["importance"], dtype=float),
                                    active_set=active_set,
                                    true_psi=true_psi,
                                    train_time_sec=float(t_sl),
                                )
                                models["super_learner"]["meta"] = sl.get("meta", {})
                            except Exception as e:
                                optional_method_errors.setdefault("super_learner", str(e))
                                if bool(optional_baseline_fail_fast):
                                    raise
                                models["super_learner"] = {"error": str(e)}

                        if bool(include_bkmr):
                            t0 = time.perf_counter()
                            try:
                                xte_stack = np.concatenate([xte, np.zeros_like(xte), xte + 1.0], axis=0)
                                if cte is None:
                                    cte_stack = None
                                else:
                                    cte_stack = np.concatenate([cte, cte, cte], axis=0)
                                yhat_bkmr_all = _fit_predict_bkmr_r(
                                    Xtr=xtr,
                                    ytr=ytr,
                                    Xte=xte_stack,
                                    Ctr=ctr,
                                    Cte=cte_stack,
                                    iter_n=int(bkmr_iter),
                                    train_max_n=int(bkmr_train_max_n),
                                    sel_start=(None if bkmr_sel_start is None else int(bkmr_sel_start)),
                                    sel_step=int(bkmr_sel_step),
                                    seed=int(seed),
                                    rscript_bin=str(bkmr_rscript_bin),
                                )
                                n_te = int(xte.shape[0])
                                yhat_bkmr = np.asarray(yhat_bkmr_all[:n_te], dtype=float)
                                yhat_bkmr_zero = np.asarray(yhat_bkmr_all[n_te : (2 * n_te)], dtype=float)
                                yhat_bkmr_shift = np.asarray(yhat_bkmr_all[(2 * n_te) :], dtype=float)
                                t_bkmr = time.perf_counter() - t0
                                models["bkmr"] = _collect_model_metrics(
                                    y_true=yte,
                                    y_pred=yhat_bkmr,
                                    h_true=h_true,
                                    h_hat=yhat_bkmr - yhat_bkmr_zero,
                                    y_base_for_shift=yhat_bkmr,
                                    y_shift_for_shift=yhat_bkmr_shift,
                                    importance=None,
                                    active_set=active_set,
                                    true_psi=true_psi,
                                    train_time_sec=float(t_bkmr),
                                )
                            except Exception as e:
                                optional_method_errors.setdefault("bkmr", str(e))
                                if bool(optional_baseline_fail_fast):
                                    raise
                                models["bkmr"] = {"error": str(e)}

                        if bool(include_bart):
                            t0 = time.perf_counter()
                            try:
                                feats_te_stack = np.concatenate([feats_te, feats_te_zero, feats_te_shift], axis=0)
                                bart = _fit_predict_bart_r(
                                    Xtr=feats_tr,
                                    ytr=ytr,
                                    Xte=feats_te_stack,
                                    n_trees=int(bart_n_trees),
                                    n_skip=int(bart_n_skip),
                                    n_post=int(bart_n_post),
                                    keep_every=int(bart_keep_every),
                                    seed=int(seed),
                                    rscript_bin=str(bart_rscript_bin),
                                )
                                n_te = int(feats_te.shape[0])
                                yhat_bart = np.asarray(bart["pred_test"][:n_te], dtype=float)
                                yhat_bart_zero = np.asarray(bart["pred_test"][n_te : (2 * n_te)], dtype=float)
                                yhat_bart_shift = np.asarray(bart["pred_test"][(2 * n_te) :], dtype=float)
                                imp_bart_all = np.asarray(bart.get("importance", np.array([], dtype=float)), dtype=float).reshape(-1)
                                imp_bart = (
                                    imp_bart_all[: int(p)]
                                    if imp_bart_all.shape[0] >= int(p)
                                    else np.zeros((int(p),), dtype=float)
                                )
                                t_bart = time.perf_counter() - t0
                                models["bart"] = _collect_model_metrics(
                                    y_true=yte,
                                    y_pred=yhat_bart,
                                    h_true=h_true,
                                    h_hat=yhat_bart - yhat_bart_zero,
                                    y_base_for_shift=yhat_bart,
                                    y_shift_for_shift=yhat_bart_shift,
                                    importance=imp_bart,
                                    active_set=active_set,
                                    true_psi=true_psi,
                                    train_time_sec=float(t_bart),
                                )
                            except Exception as e:
                                optional_method_errors.setdefault("bart", str(e))
                                if bool(optional_baseline_fail_fast):
                                    raise
                                models["bart"] = {"error": str(e)}

                        per_run.append(
                            {
                                "scenario": str(sc),
                                "n": int(n),
                                "p": int(p),
                                "k": int(k),
                                "rho": float(rho),
                                "replicate": int(rep),
                                "truth": {
                                    "active_count": int(len(active_set)),
                                    "true_psi_delta1": float(true_psi),
                                },
                                "models": models,
                            }
                        )

    groups: dict[tuple[str, int, int, float], list[dict[str, Any]]] = {}
    for row in per_run:
        key = (str(row["scenario"]), int(row["n"]), int(row["p"]), float(row["rho"]))
        groups.setdefault(key, []).append(row)

    aggregated: list[dict[str, Any]] = []
    for key, rows in groups.items():
        sc, n, p, rho = key
        model_names = sorted({str(mn) for r in rows for mn in r.get("models", {}).keys()})
        rec: dict[str, Any] = {
            "scenario": str(sc),
            "n": int(n),
            "p": int(p),
            "rho": float(rho),
            "n_runs": int(len(rows)),
            "models": {},
        }
        for mn in model_names:
            pred_mse = []
            pred_r2 = []
            train_time = []
            sel_sens = []
            sel_spec = []
            sel_fdr = []
            surf_r2 = []
            surf_slope = []
            surf_intercept = []
            joint_bias = []
            joint_rmse_sq = []
            joint_cov = []
            joint_reject = []
            for r in rows:
                m = r.get("models", {}).get(mn, {})
                pred = m.get("prediction", {})
                comp = m.get("computation", {})
                sel = m.get("selection", {})
                surf = m.get("surface", {})
                joint = m.get("joint_effect", {})
                pred_mse.append(float(pred.get("mse", float("nan"))))
                pred_r2.append(float(pred.get("r2", float("nan"))))
                train_time.append(float(comp.get("train_time_sec", float("nan"))))
                sel_sens.append(float(sel.get("sensitivity", float("nan"))))
                sel_spec.append(float(sel.get("specificity", float("nan"))))
                sel_fdr.append(float(sel.get("fdr", float("nan"))))
                surf_r2.append(float(surf.get("r2", float("nan"))))
                surf_slope.append(float(surf.get("slope", float("nan"))))
                surf_intercept.append(float(surf.get("intercept", float("nan"))))
                joint_bias.append(float(joint.get("bias", float("nan"))))
                joint_rmse_sq.append(float(joint.get("squared_error", float("nan"))))
                joint_cov.append(float(joint.get("ci95_covers_true", float("nan"))))
                joint_reject.append(float(joint.get("reject_zero", float("nan"))))
            rec["models"][mn] = {
                "prediction_mse_mean": _safe_mean(pred_mse),
                "prediction_mse_std": _safe_std(pred_mse),
                "prediction_r2_mean": _safe_mean(pred_r2),
                "train_time_sec_mean": _safe_mean(train_time),
                "selection_sensitivity_mean": _safe_mean(sel_sens),
                "selection_specificity_mean": _safe_mean(sel_spec),
                "selection_fdr_mean": _safe_mean(sel_fdr),
                "surface_r2_mean": _safe_mean(surf_r2),
                "surface_slope_mean": _safe_mean(surf_slope),
                "surface_intercept_mean": _safe_mean(surf_intercept),
                "joint_bias_mean": _safe_mean(joint_bias),
                "joint_rmse": float(np.sqrt(max(0.0, _safe_mean(joint_rmse_sq)))),
                "joint_ci95_coverage_mean": _safe_mean(joint_cov),
                "joint_reject_zero_rate": _safe_mean(joint_reject),
            }
        aggregated.append(rec)

    aggregated = sorted(aggregated, key=lambda r: (str(r["scenario"]), int(r["n"]), int(r["p"]), float(r["rho"])))
    elapsed = float(time.perf_counter() - t0_all)
    out_obj: dict[str, Any] = {
        "config": {
            "scenarios": scenarios_eff,
            "n_values": [int(x) for x in n_eff],
            "p_values": [int(x) for x in p_eff],
            "rho_values": [float(x) for x in rho_eff],
            "n_replications": int(n_replications),
            "k": int(k),
            "noise_sd": float(noise_sd),
            "test_frac": float(test_frac),
            "counteracting_effects": bool(counteracting_effects),
            "q_bins": int(q_bins),
            "qgcomp_backend": str(qg_backend),
            "qgcomp_rscript_bin": str(qgcomp_rscript_bin),
            "wqs_backend": str(wqs_backend_eff),
            "wqs_official_b": int(wqs_official_b),
            "wqs_official_validation": float(wqs_official_validation),
            "wqs_official_rh": int(wqs_official_rh),
            "wqs_rscript_bin": str(wqs_rscript_bin),
            "deepmix_arch": str(deepmix_arch),
            "deepmix_epochs": int(deepmix_epochs),
            "deepmix_hidden_dim": int(deepmix_hidden_dim),
            "deepmix_lr": float(deepmix_lr),
            "deepmix_batch_size": int(deepmix_batch_size),
            "deepmix_weight_decay": float(deepmix_weight_decay),
            "deepmix_patience": int(deepmix_patience),
            "deepmix_min_delta": float(deepmix_min_delta),
            "deepmix_device": str(deepmix_device),
            "include_elastic_net_requested": bool(include_elastic_net),
            "include_elastic_net": bool(have_en),
            "include_super_learner": bool(include_super_learner),
            "super_learner_folds": int(super_learner_folds),
            "super_learner_alpha": float(super_learner_alpha),
            "include_bkmr": bool(include_bkmr),
            "bkmr_iter": int(bkmr_iter),
            "bkmr_train_max_n": int(bkmr_train_max_n),
            "bkmr_sel_start": (None if bkmr_sel_start is None else int(bkmr_sel_start)),
            "bkmr_sel_step": int(bkmr_sel_step),
            "bkmr_rscript_bin": str(bkmr_rscript_bin),
            "include_bart": bool(include_bart),
            "bart_n_trees": int(bart_n_trees),
            "bart_n_skip": int(bart_n_skip),
            "bart_n_post": int(bart_n_post),
            "bart_keep_every": int(bart_keep_every),
            "bart_rscript_bin": str(bart_rscript_bin),
            "optional_baseline_fail_fast": bool(optional_baseline_fail_fast),
        },
        "metric_families": {
            "selection": ["sensitivity", "specificity", "fdr"],
            "joint_effect": ["bias", "rmse", "ci95_coverage", "reject_zero_rate"],
            "surface_estimation": ["intercept", "slope", "r2"],
            "prediction": ["mse", "r2"],
            "computation": ["train_time_sec"],
        },
        "per_run": per_run,
        "aggregated": aggregated,
        "total_runtime_sec": elapsed,
        "optional_method_errors": optional_method_errors,
    }

    if out is not None:
        p_out = Path(out)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    return out_obj
