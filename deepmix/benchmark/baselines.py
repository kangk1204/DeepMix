"""
Baseline methods for benchmarking DeepMix.

Each baseline implements ``fit(X, y, C)`` and returns a :class:`BaselineResult`
with ``importance``, ``selected``, and ``predict_fn``.

Included baselines (20 total):

* **Linear**: OLS, Ridge, Lasso, Elastic Net, Group Lasso
* **Trees**: Random Forest, XGBoost, CatBoost, LightGBM, BART
* **Kernel / GP**: Kernel Ridge (BKMR surrogate), BKMR (Gaussian Process)
* **Environmental mixture**: WQS, qgcomp
* **Causal / semi-parametric**: DML, Super Learner, GAM
* **Deep tabular**: MLP, FT-Transformer, TabPFN

TabPFN requires ``SCIPY_ARRAY_API=1`` (set at import time).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# TabPFN needs SCIPY_ARRAY_API=1 for scikit-learn/scipy interop on some systems.
os.environ.setdefault("SCIPY_ARRAY_API", "1")

# -------------------------------------------------------------------------
# Base protocol
# -------------------------------------------------------------------------


@dataclass
class BaselineResult:
    name: str
    model: Any
    importance: np.ndarray  # (p,) non-negative scores
    selected: np.ndarray  # (p,) binary
    predict_fn: Any  # callable(X, C) -> y_hat
    metadata: dict[str, Any] = field(default_factory=dict)


from ..utils.tabular import (
    resolve_tabpfn_subsample,
    stack_xc as _stack_xc_shared,
    is_binary_task as _is_binary_shared,
)


def _stack_xc(X: np.ndarray, C: np.ndarray | None) -> np.ndarray:
    """Thin delegate to ``deepmix.utils.tabular.stack_xc``.

    Kept as a module-local name because ~30 baselines in this file call it.
    Behavior is identical to the canonical implementation; the duplicate
    body was removed on 2026-04-19 during the orchestration refactor.
    """
    return _stack_xc_shared(X, C)


def _is_binary_task(y: np.ndarray) -> bool:
    """Thin delegate to ``deepmix.utils.tabular.is_binary_task``."""
    return _is_binary_shared(y)


def _selection_from_importance(importance: np.ndarray, k: int | None = None, quantile: float = 0.5) -> np.ndarray:
    """Binary selection via top-k or top-(1-q) quantile."""
    imp = np.abs(importance)
    p = len(imp)
    if k is not None:
        order = np.argsort(-imp)
        sel = np.zeros(p, dtype=float)
        sel[order[: min(k, p)]] = 1.0
        return sel
    thr = np.quantile(imp, quantile)
    return (imp >= thr).astype(float)


# -------------------------------------------------------------------------
# Linear baselines
# -------------------------------------------------------------------------


def _fit_linear(X: np.ndarray, y: np.ndarray, C: np.ndarray | None, kind: str) -> BaselineResult:
    from sklearn.linear_model import (
        LinearRegression,
        Ridge,
        LassoCV,
        ElasticNetCV,
        LogisticRegression,
    )

    p = X.shape[1]
    XC = _stack_xc(X, C)

    # Decide task
    is_binary = _is_binary_task(y)

    if is_binary:
        model = LogisticRegression(penalty="l2" if kind in {"ols", "ridge"} else "l1", solver="saga", max_iter=2000, C=1.0)
        model.fit(XC, y.astype(int))
        coefs = model.coef_.reshape(-1)
    else:
        if kind == "ols":
            model = LinearRegression()
        elif kind == "ridge":
            model = Ridge(alpha=1.0)
        elif kind == "lasso":
            model = LassoCV(cv=5, max_iter=5000)
        elif kind == "elastic_net":
            model = ElasticNetCV(cv=5, max_iter=5000, l1_ratio=[0.1, 0.5, 0.9])
        else:
            raise ValueError(kind)
        model.fit(XC, y)
        coefs = model.coef_.reshape(-1)

    importance = np.abs(coefs[:p])
    # For L1 methods, non-zero coefs are "selected"
    if kind in {"lasso", "elastic_net"} and not is_binary:
        selected = (np.abs(coefs[:p]) > 1e-8).astype(float)
    else:
        selected = _selection_from_importance(importance, quantile=0.6)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        XCt = _stack_xc(Xt, Ct)
        if is_binary:
            return model.predict_proba(XCt)[:, 1]
        return model.predict(XCt)

    return BaselineResult(name=kind, model=model, importance=importance, selected=selected, predict_fn=_pred)


# -------------------------------------------------------------------------
# Tree baselines
# -------------------------------------------------------------------------


def _fit_rf(X: np.ndarray, y: np.ndarray, C: np.ndarray | None) -> BaselineResult:
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

    p = X.shape[1]
    XC = _stack_xc(X, C)
    is_binary = _is_binary_task(y)
    cls = RandomForestClassifier if is_binary else RandomForestRegressor
    model = cls(n_estimators=500, min_samples_leaf=5, n_jobs=-1, random_state=0)
    model.fit(XC, y.astype(int) if is_binary else y)
    importance = model.feature_importances_[:p]
    selected = _selection_from_importance(importance, quantile=0.6)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        XCt = _stack_xc(Xt, Ct)
        if is_binary:
            return model.predict_proba(XCt)[:, 1]
        return model.predict(XCt)

    return BaselineResult(name="random_forest", model=model, importance=importance, selected=selected, predict_fn=_pred)


def _fit_xgb(X: np.ndarray, y: np.ndarray, C: np.ndarray | None) -> BaselineResult:
    import xgboost as xgb

    p = X.shape[1]
    XC = _stack_xc(X, C)
    is_binary = _is_binary_task(y)
    params = dict(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=0,
        tree_method="hist",
        n_jobs=-1,
    )
    if is_binary:
        model = xgb.XGBClassifier(**params, eval_metric="logloss")
    else:
        model = xgb.XGBRegressor(**params)
    model.fit(XC, y.astype(int) if is_binary else y)

    # Gain-based importance for exposures only
    imp_full = np.asarray(model.feature_importances_, dtype=float)
    importance = imp_full[:p]
    selected = _selection_from_importance(importance, quantile=0.6)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        XCt = _stack_xc(Xt, Ct)
        if is_binary:
            return model.predict_proba(XCt)[:, 1]
        return model.predict(XCt)

    return BaselineResult(name="xgboost", model=model, importance=importance, selected=selected, predict_fn=_pred)


# -------------------------------------------------------------------------
# CatBoost
# -------------------------------------------------------------------------


def _fit_catboost(X: np.ndarray, y: np.ndarray, C: np.ndarray | None) -> BaselineResult:
    import catboost as cb

    p = X.shape[1]
    XC = _stack_xc(X, C)
    is_binary = _is_binary_task(y)
    params = dict(
        iterations=400,
        depth=6,
        learning_rate=0.05,
        l2_leaf_reg=3.0,
        random_seed=0,
        verbose=False,
        thread_count=-1,
    )
    if is_binary:
        model = cb.CatBoostClassifier(**params)
    else:
        model = cb.CatBoostRegressor(**params)
    model.fit(XC, y.astype(int) if is_binary else y)
    imp_full = np.asarray(model.get_feature_importance(), dtype=float)
    importance = imp_full[:p]
    if importance.max() > 0:
        importance = importance / importance.max()
    selected = _selection_from_importance(importance, quantile=0.6)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        XCt = _stack_xc(Xt, Ct)
        if is_binary:
            return model.predict_proba(XCt)[:, 1]
        return model.predict(XCt)

    return BaselineResult(name="catboost", model=model, importance=importance, selected=selected, predict_fn=_pred)


# -------------------------------------------------------------------------
# LightGBM
# -------------------------------------------------------------------------


def _fit_lightgbm(X: np.ndarray, y: np.ndarray, C: np.ndarray | None) -> BaselineResult:
    import lightgbm as lgb

    p = X.shape[1]
    XC = _stack_xc(X, C)
    is_binary = _is_binary_task(y)
    params = dict(
        n_estimators=400,
        num_leaves=31,
        learning_rate=0.05,
        min_child_samples=10,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=0,
        n_jobs=-1,
        verbose=-1,
    )
    if is_binary:
        model = lgb.LGBMClassifier(**params)
    else:
        model = lgb.LGBMRegressor(**params)
    model.fit(XC, y.astype(int) if is_binary else y)
    imp_full = np.asarray(model.feature_importances_, dtype=float)
    importance = imp_full[:p]
    if importance.max() > 0:
        importance = importance / importance.max()
    selected = _selection_from_importance(importance, quantile=0.6)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        XCt = _stack_xc(Xt, Ct)
        if is_binary:
            return model.predict_proba(XCt)[:, 1]
        return model.predict(XCt)

    return BaselineResult(name="lightgbm", model=model, importance=importance, selected=selected, predict_fn=_pred)


# -------------------------------------------------------------------------
# TabPFN (prior-fitted transformer; small/medium-n large-accuracy)
# -------------------------------------------------------------------------


def _fit_tabpfn(
    X: np.ndarray,
    y: np.ndarray,
    C: np.ndarray | None,
    device: str = "cuda",
    tabpfn_subsample: int | str | None = "auto",
) -> BaselineResult:
    """
    TabPFN by PriorLabs. Uses a version-aware context cap by default.
    Importance via gradient attribution (finite difference).
    """
    import os
    os.environ.setdefault("SCIPY_ARRAY_API", "1")
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    import torch

    p = X.shape[1]
    XC = _stack_xc(X, C)
    is_binary = _is_binary_task(y)

    # TabPFN has generation-specific row limits; resolve and record the cap.
    n = len(y)
    n_fit, tabpfn_meta = resolve_tabpfn_subsample(n, tabpfn_subsample)
    rng = np.random.default_rng(0)
    idx = rng.choice(n, size=n_fit, replace=False) if n > n_fit else np.arange(n)

    tabpfn_device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    if is_binary:
        model = TabPFNClassifier(device=tabpfn_device, ignore_pretraining_limits=True)
    else:
        model = TabPFNRegressor(device=tabpfn_device, ignore_pretraining_limits=True)
    model.fit(XC[idx], y[idx].astype(int) if is_binary else y[idx])

    # Feature importance via finite-difference on a subset
    eps = 0.1
    probe_n = min(500, len(XC))
    probe = XC[:probe_n]
    base_pred = model.predict_proba(probe)[:, 1] if is_binary else model.predict(probe)
    imp = np.zeros(p)
    for j in range(p):
        Xp = probe.copy()
        Xp[:, j] += eps
        pred_j = model.predict_proba(Xp)[:, 1] if is_binary else model.predict(Xp)
        imp[j] = float(np.mean((pred_j - base_pred) ** 2))
    if imp.max() > 0:
        imp = imp / imp.max()
    selected = _selection_from_importance(imp, quantile=0.6)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        XCt = _stack_xc(Xt, Ct)
        if is_binary:
            return model.predict_proba(XCt)[:, 1]
        return model.predict(XCt)

    return BaselineResult(
        name="tabpfn",
        model=model,
        importance=imp,
        selected=selected,
        predict_fn=_pred,
        metadata={"tabpfn": tabpfn_meta},
    )


# -------------------------------------------------------------------------
# BKMR surrogate via kernel ridge (RBF)
# -------------------------------------------------------------------------


def _fit_krr(X: np.ndarray, y: np.ndarray, C: np.ndarray | None) -> BaselineResult:
    """Kernel Ridge Regression with RBF kernel — stand-in for BKMR when
    BKMR (R package) is unavailable. Importance = squared ALE slope per feature."""
    from sklearn.kernel_ridge import KernelRidge

    p = X.shape[1]
    XC = _stack_xc(X, C)
    is_binary = _is_binary_task(y)

    # Binary outcome: map to {-1,1} for KRR then sigmoid
    y_fit = y.copy()
    if is_binary:
        y_fit = 2.0 * y.astype(float) - 1.0

    # Median heuristic gamma
    med = np.median(np.linalg.norm(XC[:200] - XC[:200].mean(axis=0), axis=1))
    gamma = 1.0 / (2.0 * max(med, 1e-3) ** 2 * XC.shape[1])
    model = KernelRidge(alpha=1.0, kernel="rbf", gamma=gamma)
    model.fit(XC, y_fit)

    # Feature importance: finite-difference sensitivity
    eps = 0.1
    base = model.predict(XC[:500])
    imp = np.zeros(p)
    for j in range(p):
        Xp = XC[:500].copy()
        Xp[:, j] += eps
        imp[j] = float(np.mean((model.predict(Xp) - base) ** 2))

    # Normalize to 0–1
    if imp.max() > 0:
        imp = imp / imp.max()

    selected = _selection_from_importance(imp, quantile=0.6)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        XCt = _stack_xc(Xt, Ct)
        pred = model.predict(XCt)
        if is_binary:
            return 1.0 / (1.0 + np.exp(-pred))
        return pred

    return BaselineResult(name="krr_bkmr", model=model, importance=imp, selected=selected, predict_fn=_pred)


# -------------------------------------------------------------------------
# WQS (Weighted Quantile Sum) approximation
# -------------------------------------------------------------------------


def _fit_wqs(
    X: np.ndarray,
    y: np.ndarray,
    C: np.ndarray | None,
    n_quantiles: int = 4,
    n_bootstrap: int = 50,
) -> BaselineResult:
    """
    WQS regression approximation.

    Quantize exposures, then find weights w in simplex that maximize
    association with y (or minimize MSE). We use a differentiable
    softmax-over-weights with gradient descent under a scalar beta.

    Bootstrap aggregation yields stable weights.
    """
    import torch

    p = X.shape[1]
    n = len(y)
    is_binary = _is_binary_task(y)

    # Quantize exposures using train-set quantiles (bin edges reused on test)
    bin_edges = np.stack(
        [np.quantile(X[:, j], np.linspace(0, 1, n_quantiles + 1)) for j in range(p)],
        axis=0,
    )  # (p, n_quantiles+1)
    X_q = np.zeros_like(X)
    for j in range(p):
        X_q[:, j] = np.clip(np.digitize(X[:, j], bin_edges[j][1:-1]), 0, n_quantiles - 1).astype(float)
    X_q = X_q / (n_quantiles - 1)  # scale to [0,1]

    C_part = C if C is not None else np.zeros((n, 0))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    Xq_t = torch.tensor(X_q, dtype=torch.float32, device=device)
    C_t = torch.tensor(C_part, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.float32, device=device)

    weights_boots = np.zeros((n_bootstrap, p))
    betas = np.zeros(n_bootstrap)
    intercepts = np.zeros(n_bootstrap)
    gamma_cov = np.zeros((n_bootstrap, C_part.shape[1]))

    rng = np.random.default_rng(0)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        Xb = Xq_t[idx]
        Cb = C_t[idx]
        yb = y_t[idx]

        w_raw = torch.zeros(p, device=device, requires_grad=True)
        beta = torch.zeros(1, device=device, requires_grad=True)
        intercept = torch.zeros(1, device=device, requires_grad=True)
        gamma = torch.zeros(max(1, C_part.shape[1]), device=device, requires_grad=True)

        params = [w_raw, beta, intercept, gamma]
        opt = torch.optim.Adam(params, lr=0.05)
        for _ in range(200):
            opt.zero_grad()
            w = torch.softmax(w_raw, dim=0)
            score = Xb @ w  # (n,)
            lin = intercept + beta * score
            if C_part.shape[1] > 0:
                lin = lin + Cb @ gamma[: C_part.shape[1]]
            if is_binary:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(lin, yb)
            else:
                loss = torch.nn.functional.mse_loss(lin, yb)
            loss.backward()
            opt.step()

        with torch.no_grad():
            weights_boots[b] = torch.softmax(w_raw, dim=0).cpu().numpy()
            betas[b] = float(beta.item())
            intercepts[b] = float(intercept.item())
            if C_part.shape[1] > 0:
                gamma_cov[b] = gamma[: C_part.shape[1]].cpu().numpy()

    importance = weights_boots.mean(axis=0)  # in simplex, sums to 1
    selected = _selection_from_importance(importance, quantile=0.6)
    mean_beta = float(np.mean(betas))
    mean_intercept = float(np.mean(intercepts))
    mean_gamma = gamma_cov.mean(axis=0) if C_part.shape[1] > 0 else np.zeros(0)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        Xqt = np.zeros_like(Xt)
        for j in range(Xt.shape[1]):
            Xqt[:, j] = np.clip(np.digitize(Xt[:, j], bin_edges[j][1:-1]), 0, n_quantiles - 1).astype(float)
        Xqt /= n_quantiles - 1
        score = Xqt @ importance
        lin = mean_intercept + mean_beta * score
        if Ct is not None and Ct.shape[1] > 0:
            lin = lin + Ct @ mean_gamma
        if is_binary:
            return 1.0 / (1.0 + np.exp(-lin))
        return lin

    return BaselineResult(
        name="wqs",
        model={"weights": importance, "beta": mean_beta, "intercept": mean_intercept},
        importance=importance,
        selected=selected,
        predict_fn=_pred,
    )


# -------------------------------------------------------------------------
# qgcomp (quantile g-computation) approximation
# -------------------------------------------------------------------------


def _fit_qgcomp(X: np.ndarray, y: np.ndarray, C: np.ndarray | None, n_quantiles: int = 4) -> BaselineResult:
    """
    qgcomp approximation: linear model on quantized exposures; importance = |beta_j|.
    """
    from sklearn.linear_model import LinearRegression, LogisticRegression

    p = X.shape[1]
    is_binary = _is_binary_task(y)

    bin_edges = np.stack(
        [np.quantile(X[:, j], np.linspace(0, 1, n_quantiles + 1)) for j in range(p)],
        axis=0,
    )
    X_q = np.zeros_like(X)
    for j in range(p):
        X_q[:, j] = np.clip(np.digitize(X[:, j], bin_edges[j][1:-1]), 0, n_quantiles - 1).astype(float)
    XC = _stack_xc(X_q, C)
    if is_binary:
        model = LogisticRegression(max_iter=2000)
        model.fit(XC, y.astype(int))
        coefs = model.coef_.reshape(-1)
    else:
        model = LinearRegression()
        model.fit(XC, y)
        coefs = model.coef_.reshape(-1)

    importance = np.abs(coefs[:p])
    selected = _selection_from_importance(importance, quantile=0.6)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        Xqt = np.zeros_like(Xt)
        for j in range(Xt.shape[1]):
            Xqt[:, j] = np.clip(np.digitize(Xt[:, j], bin_edges[j][1:-1]), 0, n_quantiles - 1).astype(float)
        XCt = _stack_xc(Xqt, Ct)
        if is_binary:
            return model.predict_proba(XCt)[:, 1]
        return model.predict(XCt)

    return BaselineResult(name="qgcomp", model=model, importance=importance, selected=selected, predict_fn=_pred)


# -------------------------------------------------------------------------
# Plain MLP baseline
# -------------------------------------------------------------------------


def _fit_mlp(X: np.ndarray, y: np.ndarray, C: np.ndarray | None, epochs: int = 200, device: str | None = None) -> BaselineResult:
    import torch
    import torch.nn as nn

    p = X.shape[1]
    XC = _stack_xc(X, C)
    is_binary = _is_binary_task(y)
    d_in = XC.shape[1]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    net = nn.Sequential(
        nn.Linear(d_in, 128),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(128, 64),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(64, 1),
    ).to(device)

    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(y)

    # Internal validation split for honest model selection (avoid picking the
    # state with the lowest TRAINING loss, which biases the baseline toward
    # overfitting and inflates its apparent benchmark performance).
    rng = np.random.default_rng(0)
    perm_split = rng.permutation(n)
    n_val = max(8, int(0.15 * n))
    val_idx = perm_split[:n_val]
    tr_idx = perm_split[n_val:]
    Xt = torch.tensor(XC, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.float32, device=device).reshape(-1)
    val_idx_t = torch.tensor(val_idx, dtype=torch.long, device=device)
    tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=device)

    loss_fn = nn.BCEWithLogitsLoss() if is_binary else nn.MSELoss()

    bs = 128
    best_val = float("inf")
    best_state = None
    patience = 25
    no_improve = 0
    for ep in range(epochs):
        net.train()
        perm = tr_idx_t[torch.randperm(len(tr_idx_t), device=device)]
        for i in range(0, len(perm), bs):
            ix = perm[i : i + bs]
            opt.zero_grad()
            out = net(Xt[ix]).reshape(-1)
            loss = loss_fn(out, yt[ix])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v_out = net(Xt[val_idx_t]).reshape(-1)
            val_loss = float(loss_fn(v_out, yt[val_idx_t]).item())
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()

    # Gradient importance for exposures only
    Xt_grad = torch.tensor(XC, dtype=torch.float32, device=device, requires_grad=True)
    out = net(Xt_grad).reshape(-1)
    grads = torch.autograd.grad(out.sum(), Xt_grad)[0].detach().cpu().numpy()
    importance = np.abs(grads).mean(axis=0)[:p]
    # Normalize
    if importance.max() > 0:
        importance = importance / importance.max()
    selected = _selection_from_importance(importance, quantile=0.6)

    def _pred(Xt_: np.ndarray, Ct_: np.ndarray | None) -> np.ndarray:
        net.eval()
        XCt = _stack_xc(Xt_, Ct_)
        with torch.no_grad():
            logits = net(torch.tensor(XCt, dtype=torch.float32, device=device)).reshape(-1).cpu().numpy()
        if is_binary:
            return 1.0 / (1.0 + np.exp(-logits))
        return logits

    return BaselineResult(name="mlp", model=net, importance=importance, selected=selected, predict_fn=_pred)


# -------------------------------------------------------------------------
# Optional: FT-Transformer baseline (pure PyTorch, lightweight)
# -------------------------------------------------------------------------


def _fit_ft_transformer(X: np.ndarray, y: np.ndarray, C: np.ndarray | None, epochs: int = 200, device: str | None = None) -> BaselineResult:
    """Lightweight FT-Transformer-style tabular baseline."""
    import torch
    import torch.nn as nn

    p = X.shape[1]
    q = 0 if C is None else C.shape[1]
    is_binary = _is_binary_task(y)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    d_token = 32
    n_heads = 4
    n_layers = 3
    dropout = 0.2

    class FTTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Per-feature linear tokenizer: xj -> token of dim d_token
            # biases implement "null token"; scale by learnable weight
            self.feat_w = nn.Parameter(torch.randn(p + q, d_token) * 0.01)
            self.feat_b = nn.Parameter(torch.zeros(p + q, d_token))
            self.cls = nn.Parameter(torch.zeros(1, 1, d_token))

            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_token,
                nhead=n_heads,
                dim_feedforward=4 * d_token,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
            self.head = nn.Sequential(
                nn.LayerNorm(d_token),
                nn.Linear(d_token, 1),
            )

        def forward(self, X_full: torch.Tensor) -> torch.Tensor:
            tokens = X_full.unsqueeze(-1) * self.feat_w + self.feat_b  # (B, F, d)
            cls = self.cls.expand(X_full.size(0), -1, -1)
            seq = torch.cat([cls, tokens], dim=1)
            enc = self.encoder(seq)
            z = enc[:, 0]
            return self.head(z).squeeze(-1)

    net = FTTransformer().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss() if is_binary else nn.MSELoss()

    XC = _stack_xc(X, C)
    Xt = torch.tensor(XC, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.float32, device=device).reshape(-1)

    n = len(y)
    # Internal validation split — same rationale as _fit_mlp.
    rng = np.random.default_rng(0)
    perm_split = rng.permutation(n)
    n_val = max(8, int(0.15 * n))
    val_idx = perm_split[:n_val]
    tr_idx = perm_split[n_val:]
    val_idx_t = torch.tensor(val_idx, dtype=torch.long, device=device)
    tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=device)

    bs = 128
    best_val = float("inf")
    best_state = None
    patience = 25
    no_improve = 0
    for ep in range(epochs):
        net.train()
        perm = tr_idx_t[torch.randperm(len(tr_idx_t), device=device)]
        for i in range(0, len(perm), bs):
            ix = perm[i : i + bs]
            opt.zero_grad()
            out = net(Xt[ix])
            loss = loss_fn(out, yt[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v_out = net(Xt[val_idx_t])
            val_loss = float(loss_fn(v_out, yt[val_idx_t]).item())
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()

    # Gradient importance on exposures
    Xt_grad = Xt.clone().requires_grad_(True)
    out = net(Xt_grad)
    grads = torch.autograd.grad(out.sum(), Xt_grad)[0].detach().cpu().numpy()
    importance = np.abs(grads).mean(axis=0)[:p]
    if importance.max() > 0:
        importance = importance / importance.max()
    selected = _selection_from_importance(importance, quantile=0.6)

    def _pred(Xt_: np.ndarray, Ct_: np.ndarray | None) -> np.ndarray:
        net.eval()
        XCt = _stack_xc(Xt_, Ct_)
        with torch.no_grad():
            logits = net(torch.tensor(XCt, dtype=torch.float32, device=device)).cpu().numpy()
        if is_binary:
            return 1.0 / (1.0 + np.exp(-logits))
        return logits

    return BaselineResult(name="ft_transformer", model=net, importance=importance, selected=selected, predict_fn=_pred)


# -------------------------------------------------------------------------
# DML (Double Machine Learning via econml LinearDML)
# -------------------------------------------------------------------------


def _fit_dml(X: np.ndarray, y: np.ndarray, C: np.ndarray | None) -> BaselineResult:
    """
    Partially-linear Double Machine Learning (Chernozhukov et al.).
    Treats all exposures as "treatments" and uses Random Forest nuisance
    models. Importance = |treatment effect| per exposure.

    DML is not an outcome predictor by itself; for benchmark comparability
    the returned ``predict_fn`` uses an auxiliary outcome model fit on the
    same ``[X, C]`` features so RMSE / log-loss comparisons stay covariate-
    aware instead of collapsing to ``mean(y) + X @ coef``.
    """
    try:
        from econml.dml import LinearDML
    except ImportError:  # pragma: no cover
        raise ImportError("econml required for DML baseline")
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

    p = X.shape[1]
    is_binary = _is_binary_task(y)
    XC = _stack_xc(X, C)
    # DML with no covariates (W): treat all exposures as T, no X (effect modifier).
    # We feed covariates as W.
    W = C if (C is not None and C.size > 0) else np.zeros((len(y), 1))
    T = X
    Y = y.astype(float)

    # econml's LinearDML treats residualized outcomes as continuous regardless
    # of the original target (partialling-out step), so a regressor is the
    # correct nuisance model even when y is binary. We keep the binary
    # interpretation only at inference time by sigmoid-wrapping the final
    # linear score.
    model_y = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=0)
    model_t = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=0)

    est = LinearDML(
        model_y=model_y,
        model_t=model_t,
        discrete_treatment=False,
        random_state=0,
        cv=3,
        fit_cate_intercept=True,
    )
    # econml expects Y, T, X (effect modifiers), W (controls).
    # With fit_cate_intercept=True we can pass X=None.
    est.fit(Y, T, X=None, W=W)

    outcome_model_cls = RandomForestClassifier if is_binary else RandomForestRegressor
    outcome_model = outcome_model_cls(
        n_estimators=200,
        min_samples_leaf=5,
        random_state=0,
    )
    outcome_model.fit(XC, y.astype(int) if is_binary else y)

    # With X=None, main effects live in const_marginal_effect (or intercept_)
    cme = np.asarray(est.const_marginal_effect()).reshape(-1)  # shape (p,)
    coef = cme[:p] if cme.size >= p else np.zeros(p)
    importance = np.abs(coef)
    if importance.max() > 0:
        importance = importance / importance.max()
    selected = _selection_from_importance(importance, quantile=0.6)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        XCt = _stack_xc(Xt, Ct)
        if is_binary:
            return outcome_model.predict_proba(XCt)[:, 1]
        return outcome_model.predict(XCt)

    return BaselineResult(
        name="dml",
        model={"cate": est, "predictor": outcome_model},
        importance=importance,
        selected=selected,
        predict_fn=_pred,
    )


# -------------------------------------------------------------------------
# Super Learner (stacked cross-validated ensemble of diverse regressors)
# -------------------------------------------------------------------------


def _fit_super_learner(X: np.ndarray, y: np.ndarray, C: np.ndarray | None) -> BaselineResult:
    """
    Simple Super Learner: 5-fold CV-stacked linear combination of Lasso,
    Ridge, Random Forest, XGBoost. Final predictions use non-negative least
    squares on CV predictions.
    """
    from sklearn.linear_model import Lasso, Ridge
    from sklearn.ensemble import RandomForestRegressor
    import xgboost as xgb
    from sklearn.model_selection import KFold
    from scipy.optimize import nnls

    p = X.shape[1]
    is_binary = _is_binary_task(y)
    if is_binary:
        # For binary outcomes, fall back to elastic net pipeline
        return _fit_linear(X, y, C, "elastic_net")

    XC = _stack_xc(X, C)
    learners = {
        "lasso": Lasso(alpha=0.01, max_iter=5000),
        "ridge": Ridge(alpha=1.0),
        "rf": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=0),
        "xgb": xgb.XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, random_state=0, n_jobs=-1, tree_method="hist"),
    }

    # OOF predictions for stacking
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    oof = np.zeros((len(y), len(learners)))
    for tr_idx, val_idx in kf.split(XC):
        for i, (name, L) in enumerate(learners.items()):
            Lc = type(L)(**L.get_params()) if hasattr(L, "get_params") else L
            Lc.fit(XC[tr_idx], y[tr_idx])
            oof[val_idx, i] = Lc.predict(XC[val_idx])

    # Fit on full data for inference
    for L in learners.values():
        L.fit(XC, y)

    # Non-negative least squares for stacking weights
    weights, _ = nnls(oof, y)
    if weights.sum() <= 0:
        weights = np.ones(len(learners)) / len(learners)
    else:
        weights = weights / weights.sum()

    # Importance = weighted average of learner-level importances (for trees)
    #   + |coef| for linear models (normalized to 0–1 each).
    def _imp(L) -> np.ndarray:
        if hasattr(L, "feature_importances_"):
            v = np.asarray(L.feature_importances_, dtype=float)
        elif hasattr(L, "coef_"):
            v = np.abs(np.asarray(L.coef_, dtype=float).reshape(-1))
        else:
            v = np.zeros(XC.shape[1])
        if v.max() > 0:
            v = v / v.max()
        return v[:p]

    imp = np.zeros(p)
    for w, (name, L) in zip(weights, learners.items()):
        imp += w * _imp(L)
    if imp.max() > 0:
        imp = imp / imp.max()
    selected = _selection_from_importance(imp, quantile=0.6)

    names = list(learners.keys())

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        XCt = _stack_xc(Xt, Ct)
        preds = np.stack([learners[n].predict(XCt) for n in names], axis=1)
        return preds @ weights

    return BaselineResult(name="super_learner", model=learners, importance=imp, selected=selected, predict_fn=_pred)


# -------------------------------------------------------------------------
# Group Lasso (grouped sparsity — environmental-mixture-friendly)
# -------------------------------------------------------------------------


def _fit_group_lasso(
    X: np.ndarray,
    y: np.ndarray,
    C: np.ndarray | None,
    group_size: int = 3,
    alpha: float = 0.05,
) -> BaselineResult:
    """
    Group Lasso using block coordinate descent.  Groups exposures into
    contiguous blocks of ``group_size`` and penalizes them jointly — matches
    the block-correlated structure of NHANES-like mixtures.
    Falls back to elastic net if group_size >= p.
    """
    from sklearn.linear_model import LinearRegression

    p = X.shape[1]
    is_binary = _is_binary_task(y)
    if is_binary or group_size >= p:
        return _fit_linear(X, y, C, "elastic_net")

    XC = _stack_xc(X, C)
    n = len(y)
    q = XC.shape[1] - p  # number of covariates
    y_centered = y - y.mean()
    X_centered = XC - XC.mean(axis=0, keepdims=True)

    # Group indices: exposures 0..p-1 grouped in blocks of `group_size`, then
    # each covariate is its own group (no grouping).
    groups: list[np.ndarray] = []
    idx = 0
    while idx < p:
        groups.append(np.arange(idx, min(idx + group_size, p)))
        idx += group_size
    for j in range(p, p + q):
        groups.append(np.array([j]))

    # Block coordinate descent
    beta = np.zeros(XC.shape[1])
    X_norm = np.linalg.norm(X_centered, axis=0) ** 2
    for _ in range(300):
        for g in groups:
            # Partial residual excluding group g
            beta_g = beta.copy()
            beta_g[g] = 0.0
            r = y_centered - X_centered @ beta_g
            # OLS on group g
            try:
                b_ols = np.linalg.lstsq(X_centered[:, g], r, rcond=None)[0]
            except np.linalg.LinAlgError:
                continue
            # Group soft-threshold
            norm = np.linalg.norm(b_ols) * max(X_norm[g].max(), 1e-12) ** 0.5
            threshold = alpha * np.sqrt(len(g)) * n
            if norm <= threshold:
                beta[g] = 0.0
            else:
                beta[g] = b_ols * max(0.0, 1.0 - threshold / norm)

    intercept = float(y.mean() - XC.mean(axis=0) @ beta)
    importance = np.abs(beta[:p])
    if importance.max() > 0:
        importance = importance / importance.max()
    selected = (np.abs(beta[:p]) > 1e-6).astype(float)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        XCt = _stack_xc(Xt, Ct)
        return intercept + XCt @ beta

    return BaselineResult(
        name="group_lasso",
        model={"beta": beta, "intercept": intercept, "groups": groups},
        importance=importance,
        selected=selected,
        predict_fn=_pred,
    )


# -------------------------------------------------------------------------
# BKMR-SURROGATE (GP-ARD approximation — NOT real BKMR MCMC posterior)
# -------------------------------------------------------------------------


def _fit_bkmr(
    X: np.ndarray,
    y: np.ndarray,
    C: np.ndarray | None,
    n_restarts: int = 2,
) -> BaselineResult:
    """
    GP-ARD SURROGATE for BKMR (Bobb et al. 2015). Registered under key "bkmr"
    in `BASELINE_REGISTRY` for backward compatibility with prior benchmarks,
    but this is **not** a real BKMR implementation.

    What this is:
        h(X) ~ GP(0, σ_f^2 * RBF_ARD(X, X')) + C * gamma + noise
        fit with sklearn's GaussianProcessRegressor (type-II ML hyperparameters).
    What this is NOT:
        - No MCMC over posterior inclusion probabilities
        - No spike-and-slab or probit priors on h-component-wise inclusion
        - No variable-selection parameter δ_m (Bobb 2015 §2.3)
        - Length-scale → PIP proxy is our heuristic, not BKMR's Gibbs sampler
    If real BKMR is required for publication, call the R `bkmr` package
    through rpy2 or equivalent — not this function.

    PIP proxy: shorter ARD length-scale → higher importance. Report readers
    should treat this as "GP-ARD relevance" rather than "BKMR posterior PIP."
    """
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel

    p = X.shape[1]
    is_binary = _is_binary_task(y)
    XC = _stack_xc(X, C)
    q = XC.shape[1] - p

    # ARD-RBF with per-dimension length-scales; covariates share a kernel too.
    # Start with unit length-scales (standardized inputs expected).
    kernel = ConstantKernel(1.0) * RBF(length_scale=np.ones(XC.shape[1])) + WhiteKernel(noise_level=0.5)

    # Subsample for tractable GP fit (BKMR is O(n^3); cap n at 500 for the prior fit)
    n = len(y)
    n_fit = min(n, 800)
    rng = np.random.default_rng(0)
    idx = rng.choice(n, size=n_fit, replace=False) if n > n_fit else np.arange(n)

    y_fit = 2.0 * y[idx].astype(float) - 1.0 if is_binary else y[idx].astype(float)
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False, n_restarts_optimizer=n_restarts, alpha=0.0)
    gp.fit(XC[idx], y_fit)

    # Recover per-dimension length-scales
    k_params = gp.kernel_.get_params()
    # Find the RBF sub-kernel
    ls = None
    for k_name, kk in gp.kernel_.get_params().items():
        if isinstance(kk, RBF):
            ls = np.atleast_1d(kk.length_scale)
            break
    if ls is None or len(ls) < p:
        ls = np.ones(XC.shape[1])

    # Shorter length-scale → feature more informative. Importance = 1/ls,
    # normalized to [0,1] relative to the longest scale.
    importance = 1.0 / np.clip(ls[:p], 1e-3, None)
    if importance.max() > 0:
        importance = importance / importance.max()
    selected = _selection_from_importance(importance, quantile=0.6)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        XCt = _stack_xc(Xt, Ct)
        pred = gp.predict(XCt)
        if is_binary:
            return 1.0 / (1.0 + np.exp(-pred))
        return pred

    return BaselineResult(name="bkmr", model=gp, importance=importance, selected=selected, predict_fn=_pred)


# -------------------------------------------------------------------------
# GAM (Generalized Additive Model, pygam)
# -------------------------------------------------------------------------


def _fit_gam(X: np.ndarray, y: np.ndarray, C: np.ndarray | None) -> BaselineResult:
    """Generalized Additive Model with smooth terms per exposure."""
    try:
        from pygam import LinearGAM, LogisticGAM, s, f  # noqa: F401
    except ImportError:  # pragma: no cover
        raise ImportError("pygam required for GAM baseline")

    p = X.shape[1]
    is_binary = _is_binary_task(y)
    XC = _stack_xc(X, C)
    total = XC.shape[1]

    # Build additive terms: smooth term per feature
    from pygam import s as S

    terms = S(0)
    for j in range(1, total):
        terms = terms + S(j)

    if is_binary:
        model = LogisticGAM(terms).fit(XC, y.astype(int))
    else:
        model = LinearGAM(terms).fit(XC, y)

    # Importance: term-wise deviance explained (partial effect of each term).
    # pygam's coef_ structure is per-basis; use partial-deviance proxy via
    # `partial_dependence` magnitude.
    imp = np.zeros(p)
    for j in range(p):
        try:
            xg = np.linspace(XC[:, j].min(), XC[:, j].max(), 50)
            grid = np.tile(np.median(XC, axis=0, keepdims=True), (50, 1))
            grid[:, j] = xg
            pd = model.partial_dependence(term=j, X=grid)
            imp[j] = float(np.std(pd))
        except Exception:
            imp[j] = 0.0
    if imp.max() > 0:
        imp = imp / imp.max()
    selected = _selection_from_importance(imp, quantile=0.6)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        XCt = _stack_xc(Xt, Ct)
        if is_binary:
            return model.predict_proba(XCt)
        return model.predict(XCt)

    return BaselineResult(name="gam", model=model, importance=imp, selected=selected, predict_fn=_pred)


# -------------------------------------------------------------------------
# BART approximation (XGBoost with extreme regularization + posterior averaging)
# -------------------------------------------------------------------------


def _fit_bart(X: np.ndarray, y: np.ndarray, C: np.ndarray | None, n_trees: int = 200) -> BaselineResult:
    """
    BART surrogate using gradient-boosted trees with shrinkage + subsampling,
    averaged over multiple seeds to approximate the Bayesian posterior.
    A proper BART would require R's ``BART`` or ``dbarts`` package.
    """
    import xgboost as xgb
    from sklearn.model_selection import KFold

    p = X.shape[1]
    is_binary = _is_binary_task(y)
    XC = _stack_xc(X, C)

    params = dict(
        n_estimators=n_trees,
        max_depth=3,
        learning_rate=0.03,  # small shrinkage (BART-like)
        subsample=0.7,
        colsample_bytree=0.8,
        tree_method="hist",
        reg_alpha=0.5,
        reg_lambda=1.0,
        n_jobs=-1,
    )

    models = []
    oof = np.zeros(len(y))
    kf = KFold(n_splits=3, shuffle=True, random_state=0)
    for tr_idx, val_idx in kf.split(XC):
        if is_binary:
            m = xgb.XGBClassifier(**params, eval_metric="logloss", random_state=len(models))
            m.fit(XC[tr_idx], y[tr_idx].astype(int))
            oof[val_idx] = m.predict_proba(XC[val_idx])[:, 1]
        else:
            m = xgb.XGBRegressor(**params, random_state=len(models))
            m.fit(XC[tr_idx], y[tr_idx])
            oof[val_idx] = m.predict(XC[val_idx])
        models.append(m)

    # Refit on full data, 3 seeds, average — posterior surrogate
    full_models = []
    for s_ in range(3):
        if is_binary:
            m = xgb.XGBClassifier(**params, eval_metric="logloss", random_state=1000 + s_)
        else:
            m = xgb.XGBRegressor(**params, random_state=1000 + s_)
        m.fit(XC, y.astype(int) if is_binary else y)
        full_models.append(m)

    # Importance = avg feature_importances across seeds
    imp = np.mean([m.feature_importances_[:p] for m in full_models], axis=0)
    if imp.max() > 0:
        imp = imp / imp.max()
    selected = _selection_from_importance(imp, quantile=0.6)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        XCt = _stack_xc(Xt, Ct)
        if is_binary:
            probs = np.mean([m.predict_proba(XCt)[:, 1] for m in full_models], axis=0)
            return probs
        return np.mean([m.predict(XCt) for m in full_models], axis=0)

    return BaselineResult(name="bart", model=full_models, importance=imp, selected=selected, predict_fn=_pred)


# -------------------------------------------------------------------------
# Environmental Risk Score (ERS) — Park et al. 2014, 2017
# -------------------------------------------------------------------------


def _fit_ers(X: np.ndarray, y: np.ndarray, C: np.ndarray | None) -> BaselineResult:
    """
    Environmental Risk Score (Park, 2014 NHANES). Two-step procedure:
      1. Fit univariate regression of y on each exposure x_j (adjusted for C).
      2. ERS_i = sum_j beta_hat_j * X_{ij}, then regress y on ERS (+ C).
    This is the canonical env-tox aggregate exposure summary.
    """
    from sklearn.linear_model import LinearRegression, LogisticRegression

    p = X.shape[1]
    n = len(y)
    is_binary = _is_binary_task(y)
    q = 0 if C is None else C.shape[1]

    # Step 1: univariate coefficients (adjusted for C if provided)
    betas = np.zeros(p)
    for j in range(p):
        xj = X[:, j].reshape(-1, 1)
        feat = xj if q == 0 else np.concatenate([xj, C], axis=1)
        if is_binary:
            m = LogisticRegression(max_iter=2000, C=1e6)
            m.fit(feat, y.astype(int))
            betas[j] = float(m.coef_[0, 0])
        else:
            m = LinearRegression()
            m.fit(feat, y)
            betas[j] = float(m.coef_[0])

    # Step 2: ERS = X @ beta, then fit y ~ ERS (+ C)
    ers_tr = X @ betas
    feat_tr = ers_tr.reshape(-1, 1) if q == 0 else np.concatenate([ers_tr.reshape(-1, 1), C], axis=1)
    if is_binary:
        final = LogisticRegression(max_iter=2000)
        final.fit(feat_tr, y.astype(int))
    else:
        final = LinearRegression()
        final.fit(feat_tr, y)

    importance = np.abs(betas)
    if importance.max() > 0:
        importance = importance / importance.max()
    selected = _selection_from_importance(importance, quantile=0.6)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        ers_te = Xt @ betas
        feat_te = ers_te.reshape(-1, 1) if Ct is None or Ct.size == 0 \
            else np.concatenate([ers_te.reshape(-1, 1), Ct], axis=1)
        if is_binary:
            return final.predict_proba(feat_te)[:, 1]
        return final.predict(feat_te)

    return BaselineResult(
        name="ers",
        model={"betas": betas, "final": final},
        importance=importance,
        selected=selected,
        predict_fn=_pred,
    )


# -------------------------------------------------------------------------
# Partial Least Squares Regression (PLS) — exposomics workhorse
# -------------------------------------------------------------------------


def _fit_pls(X: np.ndarray, y: np.ndarray, C: np.ndarray | None, n_components: int | None = None) -> BaselineResult:
    """Partial Least Squares regression on exposures + covariates."""
    from sklearn.cross_decomposition import PLSRegression

    p = X.shape[1]
    XC = _stack_xc(X, C)
    is_binary = _is_binary_task(y)
    k = n_components if n_components is not None else min(5, XC.shape[1], len(y) - 1)
    k = max(1, min(k, XC.shape[1]))

    y_fit = y.astype(float).reshape(-1, 1)
    model = PLSRegression(n_components=k, scale=False)
    model.fit(XC, y_fit)

    # Importance = VIP-like: |loadings * coef|
    coef = model.coef_.reshape(-1) if model.coef_.ndim > 1 else model.coef_
    importance = np.abs(coef[:p])
    if importance.max() > 0:
        importance = importance / importance.max()
    selected = _selection_from_importance(importance, quantile=0.6)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        XCt = _stack_xc(Xt, Ct)
        pred = model.predict(XCt).reshape(-1)
        if is_binary:
            return 1.0 / (1.0 + np.exp(-pred))
        return pred

    return BaselineResult(name="pls", model=model, importance=importance, selected=selected, predict_fn=_pred)


# -------------------------------------------------------------------------
# Principal Component Regression (PCR) — classic env-epi baseline
# -------------------------------------------------------------------------


def _fit_pcr(X: np.ndarray, y: np.ndarray, C: np.ndarray | None, n_components: int | None = None) -> BaselineResult:
    """PCA on exposures, then linear regression on components + covariates."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LinearRegression, LogisticRegression

    p = X.shape[1]
    is_binary = _is_binary_task(y)
    k = n_components if n_components is not None else min(5, p)
    k = max(1, min(k, p))

    pca = PCA(n_components=k, random_state=0)
    Z = pca.fit_transform(X)
    feat = Z if C is None or C.size == 0 else np.concatenate([Z, C], axis=1)
    if is_binary:
        model = LogisticRegression(max_iter=2000)
        model.fit(feat, y.astype(int))
        coefs = model.coef_.reshape(-1)
    else:
        model = LinearRegression()
        model.fit(feat, y)
        coefs = model.coef_.reshape(-1)

    # Back-project coefs to original feature space: importance_j = |sum_k coef_k * loading_{kj}|
    loadings = pca.components_  # (k, p)
    back = loadings.T @ coefs[:k]  # (p,)
    importance = np.abs(back)
    if importance.max() > 0:
        importance = importance / importance.max()
    selected = _selection_from_importance(importance, quantile=0.6)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        Zt = pca.transform(Xt)
        ft = Zt if Ct is None or Ct.size == 0 else np.concatenate([Zt, Ct], axis=1)
        if is_binary:
            return model.predict_proba(ft)[:, 1]
        return model.predict(ft)

    return BaselineResult(
        name="pcr",
        model={"pca": pca, "model": model},
        importance=importance,
        selected=selected,
        predict_fn=_pred,
    )


# -------------------------------------------------------------------------
# Adaptive Lasso — Zou 2006
# -------------------------------------------------------------------------


def _fit_adaptive_lasso(X: np.ndarray, y: np.ndarray, C: np.ndarray | None) -> BaselineResult:
    """
    Adaptive Lasso: two-stage weighted L1.
      stage 1: Ridge to get initial beta_hat
      stage 2: Lasso on X_j / |beta_hat_j|^gamma (gamma=1)
    Delivers oracle variable selection consistency.
    """
    from sklearn.linear_model import Ridge, LassoCV, LogisticRegression

    p = X.shape[1]
    XC = _stack_xc(X, C)
    is_binary = _is_binary_task(y)

    if is_binary:
        # For binary, use unweighted L1 as fallback (logistic adaptive lasso is harder)
        m = LogisticRegression(penalty="l1", solver="saga", max_iter=3000, C=1.0)
        m.fit(XC, y.astype(int))
        coefs = m.coef_.reshape(-1)

        def _pred_bin(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
            return m.predict_proba(_stack_xc(Xt, Ct))[:, 1]

        importance = np.abs(coefs[:p])
        if importance.max() > 0:
            importance = importance / importance.max()
        selected = (np.abs(coefs[:p]) > 1e-8).astype(float)
        return BaselineResult(
            name="adaptive_lasso",
            model=m,
            importance=importance,
            selected=selected,
            predict_fn=_pred_bin,
        )

    # Stage 1: Ridge for initial estimate
    ridge = Ridge(alpha=1.0)
    ridge.fit(XC, y)
    init = ridge.coef_
    weights = 1.0 / (np.abs(init) + 1e-6)
    # Rescale X so that Lasso with uniform penalty is equivalent to weighted Lasso
    XC_rescaled = XC / weights

    lasso = LassoCV(cv=5, max_iter=5000)
    lasso.fit(XC_rescaled, y)
    coefs = lasso.coef_ / weights  # back to original scale

    importance = np.abs(coefs[:p])
    if importance.max() > 0:
        importance = importance / importance.max()
    selected = (np.abs(coefs[:p]) > 1e-8).astype(float)

    intercept = float(y.mean() - XC.mean(axis=0) @ coefs)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        XCt = _stack_xc(Xt, Ct)
        return intercept + XCt @ coefs

    return BaselineResult(
        name="adaptive_lasso",
        model={"beta": coefs, "intercept": intercept},
        importance=importance,
        selected=selected,
        predict_fn=_pred,
    )


# -------------------------------------------------------------------------
# Sparse Group Lasso — Simon et al. 2013
# -------------------------------------------------------------------------


def _fit_sparse_group_lasso(
    X: np.ndarray,
    y: np.ndarray,
    C: np.ndarray | None,
    group_size: int = 3,
    alpha: float = 0.05,
    l1_ratio: float = 0.5,
) -> BaselineResult:
    """
    Sparse Group Lasso: combines (1-l1_ratio)*group L2 + l1_ratio*individual L1.
    Implemented via block coordinate descent with proximal operator for each group.
    """
    from sklearn.linear_model import LinearRegression

    p = X.shape[1]
    is_binary = _is_binary_task(y)
    if is_binary or group_size >= p:
        return _fit_linear(X, y, C, "elastic_net")

    XC = _stack_xc(X, C)
    n = len(y)
    q = XC.shape[1] - p
    y_c = y - y.mean()
    X_c = XC - XC.mean(axis=0, keepdims=True)

    groups: list[np.ndarray] = []
    idx = 0
    while idx < p:
        groups.append(np.arange(idx, min(idx + group_size, p)))
        idx += group_size
    for j in range(p, p + q):
        groups.append(np.array([j]))

    beta = np.zeros(XC.shape[1])
    L = float(np.linalg.norm(X_c, ord=2) ** 2) + 1e-8

    for _ in range(300):
        grad = X_c.T @ (X_c @ beta - y_c) / n
        beta_new = beta.copy()
        for g in groups:
            step = beta[g] - grad[g] / L
            # Soft-threshold (L1 part) then group shrinkage (L2 part)
            step = np.sign(step) * np.maximum(np.abs(step) - alpha * l1_ratio / L, 0.0)
            norm = np.linalg.norm(step)
            group_pen = alpha * (1 - l1_ratio) * np.sqrt(len(g)) / L
            if norm <= group_pen:
                beta_new[g] = 0.0
            else:
                beta_new[g] = step * max(0.0, 1.0 - group_pen / norm)
        beta = beta_new

    intercept = float(y.mean() - XC.mean(axis=0) @ beta)
    importance = np.abs(beta[:p])
    if importance.max() > 0:
        importance = importance / importance.max()
    selected = (np.abs(beta[:p]) > 1e-6).astype(float)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        XCt = _stack_xc(Xt, Ct)
        return intercept + XCt @ beta

    return BaselineResult(
        name="sparse_group_lasso",
        model={"beta": beta, "intercept": intercept, "groups": groups},
        importance=importance,
        selected=selected,
        predict_fn=_pred,
    )


# -------------------------------------------------------------------------
# Decision Tree (CART) — classic baseline
# -------------------------------------------------------------------------


def _fit_decision_tree(X: np.ndarray, y: np.ndarray, C: np.ndarray | None) -> BaselineResult:
    from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

    p = X.shape[1]
    XC = _stack_xc(X, C)
    is_binary = _is_binary_task(y)
    cls = DecisionTreeClassifier if is_binary else DecisionTreeRegressor
    model = cls(max_depth=6, min_samples_leaf=10, random_state=0)
    model.fit(XC, y.astype(int) if is_binary else y)

    importance = model.feature_importances_[:p]
    if importance.max() > 0:
        importance = importance / importance.max()
    selected = _selection_from_importance(importance, quantile=0.6)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        XCt = _stack_xc(Xt, Ct)
        if is_binary:
            return model.predict_proba(XCt)[:, 1]
        return model.predict(XCt)

    return BaselineResult(name="decision_tree", model=model, importance=importance, selected=selected, predict_fn=_pred)


# -------------------------------------------------------------------------
# Support Vector Regression (SVR) — kernel baseline
# -------------------------------------------------------------------------


def _fit_svr(X: np.ndarray, y: np.ndarray, C: np.ndarray | None) -> BaselineResult:
    from sklearn.svm import SVR, SVC

    p = X.shape[1]
    XC = _stack_xc(X, C)
    is_binary = _is_binary_task(y)

    # Subsample for tractable kernel SVM
    n = len(y)
    n_fit = min(n, 3000)
    rng = np.random.default_rng(0)
    idx = rng.choice(n, size=n_fit, replace=False) if n > n_fit else np.arange(n)

    if is_binary:
        model = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=0)
        model.fit(XC[idx], y[idx].astype(int))
    else:
        model = SVR(kernel="rbf", C=1.0, gamma="scale", epsilon=0.1)
        model.fit(XC[idx], y[idx])

    # Importance via finite-difference
    eps = 0.1
    probe = XC[:500]
    base = model.predict_proba(probe)[:, 1] if is_binary else model.predict(probe)
    imp = np.zeros(p)
    for j in range(p):
        Xp = probe.copy()
        Xp[:, j] += eps
        pert = model.predict_proba(Xp)[:, 1] if is_binary else model.predict(Xp)
        imp[j] = float(np.mean((pert - base) ** 2))
    if imp.max() > 0:
        imp = imp / imp.max()
    selected = _selection_from_importance(imp, quantile=0.6)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        XCt = _stack_xc(Xt, Ct)
        if is_binary:
            return model.predict_proba(XCt)[:, 1]
        return model.predict(XCt)

    return BaselineResult(name="svr", model=model, importance=imp, selected=selected, predict_fn=_pred)


# -------------------------------------------------------------------------
# Registry and dispatch
# -------------------------------------------------------------------------


BASELINE_REGISTRY: dict[str, Any] = {
    "ols": lambda X, y, C, **kw: _fit_linear(X, y, C, "ols"),
    "ridge": lambda X, y, C, **kw: _fit_linear(X, y, C, "ridge"),
    "lasso": lambda X, y, C, **kw: _fit_linear(X, y, C, "lasso"),
    "elastic_net": lambda X, y, C, **kw: _fit_linear(X, y, C, "elastic_net"),
    "random_forest": lambda X, y, C, **kw: _fit_rf(X, y, C),
    "xgboost": lambda X, y, C, **kw: _fit_xgb(X, y, C),
    "catboost": lambda X, y, C, **kw: _fit_catboost(X, y, C),
    "lightgbm": lambda X, y, C, **kw: _fit_lightgbm(X, y, C),
    "tabpfn": lambda X, y, C, **kw: _fit_tabpfn(
        X,
        y,
        C,
        **{k: v for k, v in kw.items() if k in {"device", "tabpfn_subsample"}},
    ),
    "dml": lambda X, y, C, **kw: _fit_dml(X, y, C),
    "super_learner": lambda X, y, C, **kw: _fit_super_learner(X, y, C),
    "group_lasso": lambda X, y, C, **kw: _fit_group_lasso(X, y, C, **{k: v for k, v in kw.items() if k in {"group_size", "alpha"}}),
    "bkmr": lambda X, y, C, **kw: _fit_bkmr(X, y, C),
    "gam": lambda X, y, C, **kw: _fit_gam(X, y, C),
    "bart": lambda X, y, C, **kw: _fit_bart(X, y, C),
    "krr_bkmr": lambda X, y, C, **kw: _fit_krr(X, y, C),
    "wqs": lambda X, y, C, **kw: _fit_wqs(X, y, C, **{k: v for k, v in kw.items() if k in {"n_quantiles", "n_bootstrap"}}),
    "qgcomp": lambda X, y, C, **kw: _fit_qgcomp(X, y, C, **{k: v for k, v in kw.items() if k in {"n_quantiles"}}),
    "mlp": lambda X, y, C, **kw: _fit_mlp(X, y, C, **{k: v for k, v in kw.items() if k in {"epochs", "device"}}),
    "ft_transformer": lambda X, y, C, **kw: _fit_ft_transformer(X, y, C, **{k: v for k, v in kw.items() if k in {"epochs", "device"}}),
    # Env-tox specific methods widely used in published NHANES / exposomics studies
    "ers": lambda X, y, C, **kw: _fit_ers(X, y, C),
    "pls": lambda X, y, C, **kw: _fit_pls(X, y, C, **{k: v for k, v in kw.items() if k in {"n_components"}}),
    "pcr": lambda X, y, C, **kw: _fit_pcr(X, y, C, **{k: v for k, v in kw.items() if k in {"n_components"}}),
    "adaptive_lasso": lambda X, y, C, **kw: _fit_adaptive_lasso(X, y, C),
    "sparse_group_lasso": lambda X, y, C, **kw: _fit_sparse_group_lasso(X, y, C, **{k: v for k, v in kw.items() if k in {"group_size", "alpha", "l1_ratio"}}),
    "decision_tree": lambda X, y, C, **kw: _fit_decision_tree(X, y, C),
    "svr": lambda X, y, C, **kw: _fit_svr(X, y, C),
}


def fit_baseline(name: str, X: np.ndarray, y: np.ndarray, C: np.ndarray | None = None, **kwargs) -> BaselineResult:
    if name not in BASELINE_REGISTRY:
        raise KeyError(f"Unknown baseline {name!r}; choices: {list(BASELINE_REGISTRY)}")
    return BASELINE_REGISTRY[name](X, y, C, **kwargs)


def predict_baseline(result: BaselineResult, X: np.ndarray, C: np.ndarray | None = None) -> np.ndarray:
    return result.predict_fn(X, C)
