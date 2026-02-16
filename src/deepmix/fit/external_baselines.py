from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np

try:
    import pandas as pd
except ModuleNotFoundError as e:  # pragma: no cover
    raise ModuleNotFoundError(
        "deepmix.fit requires pandas. Install with `pip install -e '.[data]'`."
    ) from e

from .preprocessing import _apply_quantile_binner, _fit_quantile_binner


def _fit_predict_bkmr_r(
    *,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    Ctr: np.ndarray | None,
    Cte: np.ndarray | None,
    iter_n: int,
    train_max_n: int,
    sel_start: int | None,
    sel_step: int,
    seed: int,
    rscript_bin: str = "Rscript",
) -> np.ndarray:
    """
    Fit BKMR in R and return posterior-mean predictions on test set.
    """
    if int(iter_n) < 50:
        raise ValueError("bkmr_iter must be >= 50")
    if int(train_max_n) <= 0:
        raise ValueError("bkmr_train_max_n must be > 0")
    if int(sel_step) <= 0:
        raise ValueError("bkmr_sel_step must be > 0")

    n_tr = int(Xtr.shape[0])
    if int(train_max_n) < n_tr:
        rng = np.random.default_rng(int(seed) + 911)
        tr_idx = np.sort(rng.choice(np.arange(n_tr), size=int(train_max_n), replace=False))
        Xtr_use = np.asarray(Xtr[tr_idx], dtype=float)
        ytr_use = np.asarray(ytr[tr_idx], dtype=float)
        Ctr_use = None if Ctr is None else np.asarray(Ctr[tr_idx], dtype=float)
    else:
        Xtr_use = np.asarray(Xtr, dtype=float)
        ytr_use = np.asarray(ytr, dtype=float)
        Ctr_use = None if Ctr is None else np.asarray(Ctr, dtype=float)

    Xte_use = np.asarray(Xte, dtype=float)
    Cte_use = None if Cte is None else np.asarray(Cte, dtype=float)

    start = int(sel_start) if sel_start is not None else max(1, int(iter_n) // 2)
    start = max(1, min(int(iter_n), int(start)))

    script = r"""
suppressPackageStartupMessages(library(bkmr))
args <- commandArgs(trailingOnly=TRUE)
ztr_path <- args[[1]]
ytr_path <- args[[2]]
zte_path <- args[[3]]
xtr_path <- args[[4]]
xte_path <- args[[5]]
has_x <- as.integer(args[[6]])
iter_n <- as.integer(args[[7]])
sel_start <- as.integer(args[[8]])
sel_step <- as.integer(args[[9]])
out_path <- args[[10]]
seed <- as.integer(args[[11]])

Ztr <- as.matrix(read.csv(ztr_path, check.names=FALSE))
ytr <- as.numeric(read.csv(ytr_path, check.names=FALSE)[,1])
Zte <- as.matrix(read.csv(zte_path, check.names=FALSE))

if (has_x == 1) {
  Xtr <- as.matrix(read.csv(xtr_path, check.names=FALSE))
  Xte <- as.matrix(read.csv(xte_path, check.names=FALSE))
} else {
  Xtr <- NULL
  Xte <- NULL
}

set.seed(seed)
fit <- kmbayes(
  y=ytr,
  Z=Ztr,
  X=Xtr,
  iter=iter_n,
  family="gaussian",
  varsel=FALSE,
  verbose=FALSE
)

sel <- seq(max(1, sel_start), iter_n, by=max(1, sel_step))
if (length(sel) < 2) {
  sel <- seq(max(1, floor(iter_n / 2)), iter_n, by=1)
}
pred_draws <- SamplePred(fit=fit, Znew=Zte, Xnew=Xte, sel=sel, type="response")
pred_mean <- colMeans(pred_draws)
write.csv(data.frame(pred=pred_mean), out_path, row.names=FALSE)
"""

    with tempfile.TemporaryDirectory(prefix="deepmix_bkmr_") as td:
        td_path = Path(td)
        ztr_path = td_path / "Z_train.csv"
        ytr_path = td_path / "y_train.csv"
        zte_path = td_path / "Z_test.csv"
        xtr_path = td_path / "X_train.csv"
        xte_path = td_path / "X_test.csv"
        out_path = td_path / "pred.csv"
        r_path = td_path / "run_bkmr.R"

        pd.DataFrame(Xtr_use).to_csv(ztr_path, index=False)
        pd.DataFrame({"y": ytr_use.reshape(-1)}).to_csv(ytr_path, index=False)
        pd.DataFrame(Xte_use).to_csv(zte_path, index=False)
        has_x = 1 if Ctr_use is not None else 0
        if has_x:
            pd.DataFrame(Ctr_use).to_csv(xtr_path, index=False)
            pd.DataFrame(Cte_use).to_csv(xte_path, index=False)
        else:
            pd.DataFrame({"dummy": []}).to_csv(xtr_path, index=False)
            pd.DataFrame({"dummy": []}).to_csv(xte_path, index=False)
        r_path.write_text(script, encoding="utf-8")

        cmd = [
            str(rscript_bin),
            str(r_path),
            str(ztr_path),
            str(ytr_path),
            str(zte_path),
            str(xtr_path),
            str(xte_path),
            str(has_x),
            str(int(iter_n)),
            str(int(start)),
            str(int(sel_step)),
            str(out_path),
            str(int(seed)),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            msg = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"BKMR (R) failed: {msg}")

        pred = pd.read_csv(out_path)["pred"].to_numpy(dtype=float)
        if pred.shape[0] != Xte_use.shape[0]:
            raise RuntimeError(
                f"BKMR prediction length mismatch: expected {Xte_use.shape[0]}, got {pred.shape[0]}"
            )
        return pred


def _fit_predict_bqmr_proxy(
    *,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    Ctr: np.ndarray | None,
    Cte: np.ndarray | None,
    q_bins: int,
    quantile: float,
) -> np.ndarray:
    """
    BQMR proxy baseline: quantile regression on quantized exposure mixture features.
    (Non-Bayesian approximation for quick benchmarking.)
    """
    if not (0.0 < float(quantile) < 1.0):
        raise ValueError("bqmr_quantile must be in (0, 1)")
    if int(q_bins) < 2:
        raise ValueError("q_bins must be >= 2 for bqmr proxy")
    try:
        import statsmodels.api as sm
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "BQMR proxy requested but statsmodels is not installed. Install with `pip install statsmodels`."
        ) from e

    edges = _fit_quantile_binner(np.asarray(Xtr, dtype=float), int(q_bins))
    Xtr_q = _apply_quantile_binner(np.asarray(Xtr, dtype=float), edges, int(q_bins))
    Xte_q = _apply_quantile_binner(np.asarray(Xte, dtype=float), edges, int(q_bins))
    feats_tr = Xtr_q if Ctr is None else np.concatenate([Xtr_q, np.asarray(Ctr, dtype=float)], axis=1)
    feats_te = Xte_q if Cte is None else np.concatenate([Xte_q, np.asarray(Cte, dtype=float)], axis=1)

    exog_tr = sm.add_constant(feats_tr, has_constant="add")
    exog_te = sm.add_constant(feats_te, has_constant="add")
    mod = sm.QuantReg(np.asarray(ytr, dtype=float).reshape(-1), exog_tr)
    fit = mod.fit(q=float(quantile))
    return np.asarray(fit.predict(exog_te), dtype=float).reshape(-1)


def _fit_predict_bqmr_bayesqr_r(
    *,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    Ctr: np.ndarray | None,
    Cte: np.ndarray | None,
    q_bins: int,
    quantile: float,
    ndraw: int,
    keep: int,
    seed: int,
    rscript_bin: str = "Rscript",
) -> np.ndarray:
    """
    Bayesian quantile-mixture baseline via R `bayesQR`.
    Exposures are quantized (q bins), then fitted with Bayesian quantile regression.
    """
    if not (0.0 < float(quantile) < 1.0):
        raise ValueError("bqmr_quantile must be in (0, 1)")
    if int(q_bins) < 2:
        raise ValueError("q_bins must be >= 2 for bqmr_bayes")
    if int(ndraw) < 200:
        raise ValueError("bqmr_bayes_ndraw must be >= 200")
    if int(keep) <= 0:
        raise ValueError("bqmr_bayes_keep must be > 0")

    edges = _fit_quantile_binner(np.asarray(Xtr, dtype=float), int(q_bins))
    Xtr_q = _apply_quantile_binner(np.asarray(Xtr, dtype=float), edges, int(q_bins))
    Xte_q = _apply_quantile_binner(np.asarray(Xte, dtype=float), edges, int(q_bins))
    feats_tr = Xtr_q if Ctr is None else np.concatenate([Xtr_q, np.asarray(Ctr, dtype=float)], axis=1)
    feats_te = Xte_q if Cte is None else np.concatenate([Xte_q, np.asarray(Cte, dtype=float)], axis=1)

    script = r"""
suppressPackageStartupMessages(library(bayesQR))
args <- commandArgs(trailingOnly=TRUE)
xtr_path <- args[[1]]
ytr_path <- args[[2]]
xte_path <- args[[3]]
tau <- as.numeric(args[[4]])
ndraw <- as.integer(args[[5]])
keep <- as.integer(args[[6]])
seed <- as.integer(args[[7]])
out_path <- args[[8]]

Xtr <- as.matrix(read.csv(xtr_path, check.names=FALSE))
ytr <- as.numeric(read.csv(ytr_path, check.names=FALSE)[,1])
Xte <- as.matrix(read.csv(xte_path, check.names=FALSE))

dtr <- as.data.frame(Xtr)
dtr$y <- ytr
dte <- as.data.frame(Xte)
names(dte) <- names(dtr)[names(dtr) != "y"]

set.seed(seed)
fit <- bayesQR(y ~ ., data=dtr, quantile=tau, ndraw=ndraw, keep=keep)
if (length(fit) < 1 || is.null(fit[[1]]$betadraw)) {
  stop("bayesQR fit did not return posterior draws")
}
beta_draw <- fit[[1]]$betadraw
beta_hat <- colMeans(beta_draw)
Xmm <- model.matrix(y ~ ., data=data.frame(y=rep(0, nrow(dte)), dte))
if (ncol(Xmm) != length(beta_hat)) {
  stop("Dimension mismatch between model matrix and posterior beta")
}
pred <- as.vector(Xmm %*% beta_hat)
write.csv(data.frame(pred=pred), out_path, row.names=FALSE)
"""

    with tempfile.TemporaryDirectory(prefix="deepmix_bqmr_") as td:
        td_path = Path(td)
        xtr_path = td_path / "X_train.csv"
        ytr_path = td_path / "y_train.csv"
        xte_path = td_path / "X_test.csv"
        out_path = td_path / "pred.csv"
        r_path = td_path / "run_bqmr.R"

        pd.DataFrame(feats_tr).to_csv(xtr_path, index=False)
        pd.DataFrame({"y": np.asarray(ytr, dtype=float).reshape(-1)}).to_csv(ytr_path, index=False)
        pd.DataFrame(feats_te).to_csv(xte_path, index=False)
        r_path.write_text(script, encoding="utf-8")

        cmd = [
            str(rscript_bin),
            str(r_path),
            str(xtr_path),
            str(ytr_path),
            str(xte_path),
            str(float(quantile)),
            str(int(ndraw)),
            str(int(keep)),
            str(int(seed)),
            str(out_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            msg = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"BQMR bayesQR (R) failed: {msg}")

        pred = pd.read_csv(out_path)["pred"].to_numpy(dtype=float)
        if pred.shape[0] != feats_te.shape[0]:
            raise RuntimeError(
                f"BQMR bayes prediction length mismatch: expected {feats_te.shape[0]}, got {pred.shape[0]}"
            )
        return pred
