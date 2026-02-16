from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

try:
    import pandas as pd
except ModuleNotFoundError as e:  # pragma: no cover
    raise ModuleNotFoundError(
        "deepmix.fit requires pandas. Install with `pip install -e '.[data]'`."
    ) from e

from .preprocessing import _apply_quantile_binner, _fit_quantile_binner


def _r_subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    cur = str(env.get("R_LIBS_USER", "")).strip()
    if cur:
        return env
    local_default = Path.home() / ".deepmix_r_lib"
    if local_default.exists():
        env["R_LIBS_USER"] = str(local_default)
        # Keep DeepMix R baselines isolated from potentially incompatible
        # global/site libraries on the host machine.
        env["R_LIBS_SITE"] = ""
        env.pop("R_LIBS", None)
    return env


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
        proc = subprocess.run(cmd, capture_output=True, text=True, env=_r_subprocess_env())
        if proc.returncode != 0:
            msg = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"BKMR (R) failed: {msg}")

        pred = pd.read_csv(out_path)["pred"].to_numpy(dtype=float)
        if pred.shape[0] != Xte_use.shape[0]:
            raise RuntimeError(
                f"BKMR prediction length mismatch: expected {Xte_use.shape[0]}, got {pred.shape[0]}"
            )
        return pred


def _fit_predict_bart_r(
    *,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    n_trees: int,
    n_skip: int,
    n_post: int,
    keep_every: int,
    seed: int,
    rscript_bin: str = "Rscript",
) -> dict[str, np.ndarray]:
    """
    Fit BART in R (dbarts package) and return posterior-mean predictions and variable importance.
    """
    if int(n_trees) <= 0:
        raise ValueError("n_trees must be > 0 for BART baseline")
    if int(n_skip) < 0:
        raise ValueError("n_skip must be >= 0 for BART baseline")
    if int(n_post) <= 0:
        raise ValueError("n_post must be > 0 for BART baseline")
    if int(keep_every) <= 0:
        raise ValueError("keep_every must be > 0 for BART baseline")

    xtr = np.asarray(Xtr, dtype=float)
    ytr2 = np.asarray(ytr, dtype=float).reshape(-1)
    xte = np.asarray(Xte, dtype=float)
    if xtr.ndim != 2 or xte.ndim != 2:
        raise ValueError("Xtr/Xte must be 2D for BART baseline")
    if xtr.shape[1] != xte.shape[1]:
        raise ValueError("Xtr/Xte feature dimension mismatch for BART baseline")
    if ytr2.shape[0] != xtr.shape[0]:
        raise ValueError("ytr length mismatch for BART baseline")

    script = r"""
suppressPackageStartupMessages(library(dbarts))
args <- commandArgs(trailingOnly=TRUE)
xtr_path <- args[[1]]
ytr_path <- args[[2]]
xte_path <- args[[3]]
ntree <- as.integer(args[[4]])
nskip <- as.integer(args[[5]])
ndpost <- as.integer(args[[6]])
keepevery <- as.integer(args[[7]])
seed <- as.integer(args[[8]])
pred_tr_path <- args[[9]]
pred_te_path <- args[[10]]
imp_path <- args[[11]]

Xtr <- as.matrix(read.csv(xtr_path, check.names=FALSE))
ytr <- as.numeric(read.csv(ytr_path, check.names=FALSE)[,1])
Xte <- as.matrix(read.csv(xte_path, check.names=FALSE))

set.seed(seed)
fit <- dbarts::bart(
  x.train=Xtr,
  y.train=ytr,
  x.test=Xte,
  ntree=ntree,
  nskip=nskip,
  ndpost=ndpost,
  keepevery=keepevery,
  verbose=FALSE
)

pred_tr <- colMeans(fit$yhat.train)
pred_te <- colMeans(fit$yhat.test)

imp <- rep(NA_real_, ncol(Xtr))
vc <- fit$varcount
if (!is.null(vc)) {
  if (is.matrix(vc) && ncol(vc) == ncol(Xtr)) {
    imp <- colMeans(vc)
  } else if (is.numeric(vc) && length(vc) == ncol(Xtr)) {
    imp <- as.numeric(vc)
  }
}

write.csv(data.frame(pred=pred_tr), pred_tr_path, row.names=FALSE)
write.csv(data.frame(pred=pred_te), pred_te_path, row.names=FALSE)
write.csv(data.frame(importance=imp), imp_path, row.names=FALSE)
"""

    with tempfile.TemporaryDirectory(prefix="deepmix_bart_") as td:
        td_path = Path(td)
        xtr_path = td_path / "X_train.csv"
        ytr_path = td_path / "y_train.csv"
        xte_path = td_path / "X_test.csv"
        pred_tr_path = td_path / "pred_train.csv"
        pred_te_path = td_path / "pred_test.csv"
        imp_path = td_path / "importance.csv"
        r_path = td_path / "run_bart.R"

        pd.DataFrame(xtr).to_csv(xtr_path, index=False)
        pd.DataFrame({"y": ytr2}).to_csv(ytr_path, index=False)
        pd.DataFrame(xte).to_csv(xte_path, index=False)
        r_path.write_text(script, encoding="utf-8")

        cmd = [
            str(rscript_bin),
            str(r_path),
            str(xtr_path),
            str(ytr_path),
            str(xte_path),
            str(int(n_trees)),
            str(int(n_skip)),
            str(int(n_post)),
            str(int(keep_every)),
            str(int(seed)),
            str(pred_tr_path),
            str(pred_te_path),
            str(imp_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=_r_subprocess_env())
        if proc.returncode != 0:
            msg = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"BART (R dbarts) failed: {msg}")

        pred_tr = pd.read_csv(pred_tr_path)["pred"].to_numpy(dtype=float)
        pred_te = pd.read_csv(pred_te_path)["pred"].to_numpy(dtype=float)
        imp = pd.read_csv(imp_path)["importance"].to_numpy(dtype=float)
        if pred_tr.shape[0] != xtr.shape[0]:
            raise RuntimeError(
                f"BART train prediction length mismatch: expected {xtr.shape[0]}, got {pred_tr.shape[0]}"
            )
        if pred_te.shape[0] != xte.shape[0]:
            raise RuntimeError(
                f"BART test prediction length mismatch: expected {xte.shape[0]}, got {pred_te.shape[0]}"
            )
        if imp.shape[0] != xtr.shape[1]:
            imp = np.full((xtr.shape[1],), np.nan, dtype=float)
        return {
            "pred_train": np.asarray(pred_tr, dtype=float),
            "pred_test": np.asarray(pred_te, dtype=float),
            "importance": np.asarray(imp, dtype=float),
        }


def _fit_predict_qgcomp_r(
    *,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    Ctr: np.ndarray | None,
    Cte: np.ndarray | None,
    q_bins: int,
    seed: int,
    rscript_bin: str = "Rscript",
    sample_weight_train: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Fit qgcomp in R (official package) and return train/test predictions + exposure summaries.
    """
    if int(q_bins) < 2:
        raise ValueError("q_bins must be >= 2 for qgcomp official baseline")

    Xtr2 = np.asarray(Xtr, dtype=float)
    Xte2 = np.asarray(Xte, dtype=float)
    ytr2 = np.asarray(ytr, dtype=float).reshape(-1)
    Ctr2 = None if Ctr is None else np.asarray(Ctr, dtype=float)
    Cte2 = None if Cte is None else np.asarray(Cte, dtype=float)
    if Xtr2.ndim != 2 or Xte2.ndim != 2:
        raise ValueError("Xtr/Xte must be 2D")
    if Xtr2.shape[1] != Xte2.shape[1]:
        raise ValueError("Xtr/Xte exposure dimension mismatch")
    if ytr2.shape[0] != Xtr2.shape[0]:
        raise ValueError("ytr length mismatch")
    if Ctr2 is not None and Cte2 is not None and Ctr2.shape[1] != Cte2.shape[1]:
        raise ValueError("Ctr/Cte confounder dimension mismatch")
    if (Ctr2 is None) != (Cte2 is None):
        raise ValueError("Ctr and Cte must both be None or both be provided")

    p = int(Xtr2.shape[1])
    k = 0 if Ctr2 is None else int(Ctr2.shape[1])
    exp_cols = [f"exp_{i:03d}" for i in range(p)]
    conf_cols = [f"conf_{j:03d}" for j in range(k)]

    dtr = pd.DataFrame(Xtr2, columns=exp_cols)
    dte = pd.DataFrame(Xte2, columns=exp_cols)
    if Ctr2 is not None and Cte2 is not None:
        for j, nm in enumerate(conf_cols):
            dtr[nm] = Ctr2[:, j]
            dte[nm] = Cte2[:, j]
    dtr["y"] = ytr2
    if sample_weight_train is not None:
        w = np.asarray(sample_weight_train, dtype=float).reshape(-1)
        if w.shape[0] != dtr.shape[0]:
            raise ValueError("sample_weight_train length mismatch for qgcomp official baseline")
        dtr["w"] = np.clip(w, a_min=1e-12, a_max=None)

    script = r"""
suppressPackageStartupMessages(library(qgcomp))
args <- commandArgs(trailingOnly=TRUE)
dtr_path <- args[[1]]
dte_path <- args[[2]]
q_bins <- as.integer(args[[3]])
seed <- as.integer(args[[4]])
pred_tr_path <- args[[5]]
pred_te_path <- args[[6]]
beta_exp_path <- args[[7]]
beta_conf_path <- args[[8]]
weights_path <- args[[9]]
meta_path <- args[[10]]

dtr <- read.csv(dtr_path, check.names=FALSE)
dte <- read.csv(dte_path, check.names=FALSE)
if (!("y" %in% names(dte))) dte$y <- 0.0
exp_names <- grep("^exp_", names(dtr), value=TRUE)
conf_names <- grep("^conf_", names(dtr), value=TRUE)
if (length(exp_names) < 1) stop("No exposure columns found")

rhs_terms <- c(exp_names, conf_names)
fml <- stats::as.formula(paste("y ~", paste(rhs_terms, collapse=" + ")))

fit_fn <- NULL
fit_fn_name <- NA_character_
if (exists("qgcomp.glm.noboot")) {
  fit_fn <- get("qgcomp.glm.noboot")
  fit_fn_name <- "qgcomp.glm.noboot"
} else if (exists("qgcomp.noboot")) {
  fit_fn <- get("qgcomp.noboot")
  fit_fn_name <- "qgcomp.noboot"
} else {
  stop("No qgcomp noboot function found in qgcomp package")
}

set.seed(seed)
fit <- NULL
if ("w" %in% names(dtr)) {
  fit <- tryCatch(
    fit_fn(fml, expnms=exp_names, data=dtr, family=gaussian(), q=q_bins, weights=dtr$w),
    error=function(e) NULL
  )
}
if (is.null(fit)) {
  fit <- fit_fn(fml, expnms=exp_names, data=dtr, family=gaussian(), q=q_bins)
}

pred_tr <- as.numeric(stats::predict(fit, newdata=dtr, type="response"))
pred_te <- as.numeric(stats::predict(fit, newdata=dte, type="response"))

coef_fit <- NULL
coef_fit <- tryCatch(stats::coef(fit$fit), error=function(e) NULL)
if (is.null(coef_fit)) {
  coef_fit <- tryCatch(stats::coef(fit), error=function(e) NULL)
}

beta_exp <- rep(NA_real_, length(exp_names))
names(beta_exp) <- exp_names
beta_conf <- rep(NA_real_, length(conf_names))
names(beta_conf) <- conf_names
if (!is.null(coef_fit)) {
  for (nm in exp_names) {
    if (nm %in% names(coef_fit)) beta_exp[nm] <- as.numeric(coef_fit[[nm]])
  }
  for (nm in conf_names) {
    if (nm %in% names(coef_fit)) beta_conf[nm] <- as.numeric(coef_fit[[nm]])
  }
}

psi <- suppressWarnings(as.numeric(fit$psi))
if (!is.finite(psi)) {
  if (sum(is.finite(beta_exp)) > 0) {
    psi <- as.numeric(sum(beta_exp, na.rm=TRUE))
  } else {
    psi <- NA_real_
  }
}

weights <- rep(NA_real_, length(exp_names))
names(weights) <- exp_names
w_obj <- fit$weights
if (!is.null(w_obj)) {
  if (is.numeric(w_obj) && length(w_obj) == length(exp_names)) {
    names(weights) <- exp_names
    weights <- as.numeric(w_obj)
  } else if (is.matrix(w_obj) && nrow(w_obj) == length(exp_names)) {
    weights <- as.numeric(rowMeans(w_obj, na.rm=TRUE))
    rn <- rownames(w_obj)
    if (!is.null(rn) && length(rn) == length(exp_names)) names(weights) <- rn
  } else if (is.data.frame(w_obj)) {
    nn <- names(w_obj)
    name_col <- nn[grep("mix|exp|var|name", tolower(nn))][1]
    w_col <- nn[grep("weight|w", tolower(nn))][1]
    if (!is.na(name_col) && !is.na(w_col)) {
      for (i in seq_len(nrow(w_obj))) {
        key <- as.character(w_obj[[name_col]][i])
        if (key %in% exp_names) {
          weights[key] <- as.numeric(w_obj[[w_col]][i])
        }
      }
    }
  }
}
if (sum(is.finite(weights)) == 0 && is.finite(psi) && abs(psi) > 1e-12 && sum(is.finite(beta_exp)) > 0) {
  weights <- beta_exp / psi
}

write.csv(data.frame(pred=pred_tr), pred_tr_path, row.names=FALSE)
write.csv(data.frame(pred=pred_te), pred_te_path, row.names=FALSE)
write.csv(data.frame(exposure=exp_names, beta=as.numeric(beta_exp)), beta_exp_path, row.names=FALSE)
write.csv(data.frame(confounder=conf_names, beta=as.numeric(beta_conf)), beta_conf_path, row.names=FALSE)
write.csv(data.frame(exposure=exp_names, weight=as.numeric(weights)), weights_path, row.names=FALSE)
write.csv(
  data.frame(
    key=c("psi", "fit_function", "qgcomp_version"),
    value=c(as.character(psi), as.character(fit_fn_name), as.character(utils::packageVersion("qgcomp")))
  ),
  meta_path,
  row.names=FALSE
)
"""

    with tempfile.TemporaryDirectory(prefix="deepmix_qgcomp_") as td:
        td_path = Path(td)
        dtr_path = td_path / "train.csv"
        dte_path = td_path / "test.csv"
        pred_tr_path = td_path / "pred_train.csv"
        pred_te_path = td_path / "pred_test.csv"
        beta_exp_path = td_path / "beta_exposure.csv"
        beta_conf_path = td_path / "beta_confounder.csv"
        weights_path = td_path / "weights.csv"
        meta_path = td_path / "meta.csv"
        r_path = td_path / "run_qgcomp.R"

        dtr.to_csv(dtr_path, index=False)
        dte.to_csv(dte_path, index=False)
        r_path.write_text(script, encoding="utf-8")

        cmd = [
            str(rscript_bin),
            str(r_path),
            str(dtr_path),
            str(dte_path),
            str(int(q_bins)),
            str(int(seed)),
            str(pred_tr_path),
            str(pred_te_path),
            str(beta_exp_path),
            str(beta_conf_path),
            str(weights_path),
            str(meta_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=_r_subprocess_env())
        if proc.returncode != 0:
            msg = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"qgcomp (R) failed: {msg}")

        pred_tr = pd.read_csv(pred_tr_path)["pred"].to_numpy(dtype=float)
        pred_te = pd.read_csv(pred_te_path)["pred"].to_numpy(dtype=float)
        if pred_tr.shape[0] != Xtr2.shape[0]:
            raise RuntimeError(f"qgcomp train prediction length mismatch: expected {Xtr2.shape[0]}, got {pred_tr.shape[0]}")
        if pred_te.shape[0] != Xte2.shape[0]:
            raise RuntimeError(f"qgcomp test prediction length mismatch: expected {Xte2.shape[0]}, got {pred_te.shape[0]}")

        beta_exp_df = pd.read_csv(beta_exp_path)
        beta_conf_df = pd.read_csv(beta_conf_path)
        weights_df = pd.read_csv(weights_path)
        meta_df = pd.read_csv(meta_path)
        meta_map = {str(r["key"]): str(r["value"]) for _, r in meta_df.iterrows()}
        psi = float(meta_map.get("psi", "nan"))
        return {
            "pred_train": pred_tr,
            "pred_test": pred_te,
            "beta_exposures": beta_exp_df["beta"].to_numpy(dtype=float),
            "beta_confounders": beta_conf_df["beta"].to_numpy(dtype=float),
            "weights": weights_df["weight"].to_numpy(dtype=float),
            "psi": psi,
            "fit_function": str(meta_map.get("fit_function", "")),
            "qgcomp_version": str(meta_map.get("qgcomp_version", "")),
        }


def _fit_predict_wqs_r(
    *,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    Ctr: np.ndarray | None,
    Cte: np.ndarray | None,
    q_bins: int,
    direction: str,
    b_iter: int,
    validation_frac: float,
    rh: int,
    seed: int,
    rscript_bin: str = "Rscript",
    sample_weight_train: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Fit WQS in R (official gWQS package) and return train/test predictions + exposure summaries.
    """
    if int(q_bins) < 2:
        raise ValueError("q_bins must be >= 2 for WQS official baseline")
    d = str(direction).strip().lower()
    if d not in ("positive", "negative"):
        raise ValueError("direction for WQS official baseline must be 'positive' or 'negative'")
    if int(b_iter) <= 0:
        raise ValueError("b_iter must be > 0 for WQS official baseline")
    if not (0.0 < float(validation_frac) < 1.0):
        raise ValueError("validation_frac must be in (0, 1) for WQS official baseline")
    if int(rh) <= 0:
        raise ValueError("rh must be > 0 for WQS official baseline")

    Xtr2 = np.asarray(Xtr, dtype=float)
    Xte2 = np.asarray(Xte, dtype=float)
    ytr2 = np.asarray(ytr, dtype=float).reshape(-1)
    Ctr2 = None if Ctr is None else np.asarray(Ctr, dtype=float)
    Cte2 = None if Cte is None else np.asarray(Cte, dtype=float)
    if Xtr2.ndim != 2 or Xte2.ndim != 2:
        raise ValueError("Xtr/Xte must be 2D")
    if Xtr2.shape[1] != Xte2.shape[1]:
        raise ValueError("Xtr/Xte exposure dimension mismatch")
    if ytr2.shape[0] != Xtr2.shape[0]:
        raise ValueError("ytr length mismatch")
    if Ctr2 is not None and Cte2 is not None and Ctr2.shape[1] != Cte2.shape[1]:
        raise ValueError("Ctr/Cte confounder dimension mismatch")
    if (Ctr2 is None) != (Cte2 is None):
        raise ValueError("Ctr and Cte must both be None or both be provided")

    p = int(Xtr2.shape[1])
    k = 0 if Ctr2 is None else int(Ctr2.shape[1])
    exp_cols = [f"exp_{i:03d}" for i in range(p)]
    conf_cols = [f"conf_{j:03d}" for j in range(k)]

    dtr = pd.DataFrame(Xtr2, columns=exp_cols)
    dte = pd.DataFrame(Xte2, columns=exp_cols)
    if Ctr2 is not None and Cte2 is not None:
        for j, nm in enumerate(conf_cols):
            dtr[nm] = Ctr2[:, j]
            dte[nm] = Cte2[:, j]
    dtr["y"] = ytr2
    if sample_weight_train is not None:
        w = np.asarray(sample_weight_train, dtype=float).reshape(-1)
        if w.shape[0] != dtr.shape[0]:
            raise ValueError("sample_weight_train length mismatch for WQS official baseline")
        dtr["w"] = np.clip(w, a_min=1e-12, a_max=None)

    script = r"""
suppressPackageStartupMessages(library(gWQS))
args <- commandArgs(trailingOnly=TRUE)
dtr_path <- args[[1]]
dte_path <- args[[2]]
q_bins <- as.integer(args[[3]])
b_iter <- as.integer(args[[4]])
validation_frac <- as.numeric(args[[5]])
b1_pos <- as.integer(args[[6]]) == 1
rh <- as.integer(args[[7]])
seed <- as.integer(args[[8]])
pred_tr_path <- args[[9]]
pred_te_path <- args[[10]]
weights_path <- args[[11]]
beta_conf_path <- args[[12]]
meta_path <- args[[13]]

dtr <- read.csv(dtr_path, check.names=FALSE)
dte <- read.csv(dte_path, check.names=FALSE)
if (!("y" %in% names(dte))) dte$y <- 0.0
exp_names <- grep("^exp_", names(dtr), value=TRUE)
conf_names <- grep("^conf_", names(dtr), value=TRUE)
if (length(exp_names) < 1) stop("No exposure columns found")

rhs <- "wqs"
if (length(conf_names) > 0) rhs <- paste(c("wqs", conf_names), collapse=" + ")
fml <- stats::as.formula(paste("y ~", rhs))

set.seed(seed)
fit <- NULL
fit <- tryCatch(
  gWQS::gwqs(
    formula=fml,
    mix_name=exp_names,
    data=dtr,
    q=q_bins,
    validation=validation_frac,
    b=b_iter,
    b1_pos=b1_pos,
    family="gaussian",
    rh=rh
  ),
  error=function(e) NULL
)
if (is.null(fit)) {
  fit <- tryCatch(
    gWQS::gwqs(
      formula=fml,
      mix_name=exp_names,
      data=dtr,
      q=q_bins,
      validation=validation_frac,
      b=b_iter,
      b1_pos=b1_pos,
      family="gaussian"
    ),
    error=function(e) NULL
  )
}
if (is.null(fit) && ("w" %in% names(dtr))) {
  fit <- tryCatch(
    gWQS::gwqs(
      formula=fml,
      mix_name=exp_names,
      data=dtr,
      q=q_bins,
      validation=validation_frac,
      b=b_iter,
      b1_pos=b1_pos,
      family="gaussian",
      weights=dtr$w
    ),
    error=function(e) NULL
  )
}
if (is.null(fit)) stop("gWQS::gwqs fit failed")

to_numeric_vec <- function(x) {
  if (is.null(x)) return(numeric(0))
  if (is.list(x) && !is.data.frame(x)) {
    if ("df_pred" %in% names(x)) {
      dp <- x[["df_pred"]]
      if (is.data.frame(dp)) {
        if ("ypred" %in% names(dp)) return(suppressWarnings(as.numeric(dp[["ypred"]])))
        if (ncol(dp) >= 1) return(suppressWarnings(as.numeric(dp[[ncol(dp)]])))
      }
    }
    if ("fit" %in% names(x)) return(suppressWarnings(as.numeric(unlist(x[["fit"]], use.names=FALSE))))
    if ("pred" %in% names(x)) return(suppressWarnings(as.numeric(unlist(x[["pred"]], use.names=FALSE))))
  }
  suppressWarnings(as.numeric(unlist(x, use.names=FALSE)))
}

pred_tr_raw <- tryCatch(stats::predict(fit, newdata=dtr, type="response"), error=function(e) e)
pred_te_raw <- tryCatch(stats::predict(fit, newdata=dte, type="response"), error=function(e) e)
if (inherits(pred_tr_raw, "error")) {
  stop(paste("gWQS::predict(train) failed:", conditionMessage(pred_tr_raw)))
}
if (inherits(pred_te_raw, "error")) {
  stop(paste("gWQS::predict(test) failed:", conditionMessage(pred_te_raw)))
}
pred_tr <- to_numeric_vec(pred_tr_raw)
pred_te <- to_numeric_vec(pred_te_raw)
if (length(pred_tr) != nrow(dtr) || length(pred_te) != nrow(dte)) {
  stop("gWQS::predict returned unexpected length")
}

coef_fit_raw <- tryCatch(stats::coef(fit), error=function(e) NULL)
coef_fit <- NULL
if (!is.null(coef_fit_raw)) {
  if (is.list(coef_fit_raw) && !is.data.frame(coef_fit_raw) && ("coefficients" %in% names(coef_fit_raw))) {
    coef_fit_raw <- coef_fit_raw[["coefficients"]]
  }
  coef_fit <- tryCatch(unlist(coef_fit_raw, use.names=TRUE), error=function(e) NULL)
}
psi <- NA_real_
beta_conf <- rep(NA_real_, length(conf_names))
names(beta_conf) <- conf_names
if (!is.null(coef_fit)) {
  if ("wqs" %in% names(coef_fit)) psi <- suppressWarnings(as.numeric(coef_fit[["wqs"]]))[1]
  for (nm in conf_names) {
    if (nm %in% names(coef_fit)) beta_conf[nm] <- suppressWarnings(as.numeric(coef_fit[[nm]]))[1]
  }
}

weights <- rep(NA_real_, length(exp_names))
names(weights) <- exp_names
w_obj <- fit$final_weights
if (!is.null(w_obj)) {
  if (is.numeric(w_obj) && length(w_obj) == length(exp_names)) {
    weights <- as.numeric(w_obj)
    names(weights) <- exp_names
  } else if (is.matrix(w_obj) && nrow(w_obj) == length(exp_names)) {
    weights <- as.numeric(rowMeans(w_obj, na.rm=TRUE))
    rn <- rownames(w_obj)
    if (!is.null(rn) && length(rn) == length(exp_names)) names(weights) <- rn
  } else if (is.data.frame(w_obj)) {
    nn <- names(w_obj)
    name_col <- nn[grep("mix|exp|var|name", tolower(nn))][1]
    w_col <- nn[grep("mean_weight|weight|w", tolower(nn))][1]
    if (!is.na(name_col) && !is.na(w_col)) {
      for (i in seq_len(nrow(w_obj))) {
        key <- as.character(w_obj[[name_col]][i])
        if (key %in% exp_names) {
          weights[key] <- as.numeric(w_obj[[w_col]][i])
        }
      }
    }
  }
}
if (sum(is.finite(weights)) == 0) {
  weights <- rep(1.0 / length(exp_names), length(exp_names))
  names(weights) <- exp_names
}
weights <- pmax(0.0, weights)
w_sum <- sum(weights, na.rm=TRUE)
if (is.finite(w_sum) && w_sum > 0) {
  weights <- weights / w_sum
}

write.csv(data.frame(pred=pred_tr), pred_tr_path, row.names=FALSE)
write.csv(data.frame(pred=pred_te), pred_te_path, row.names=FALSE)
write.csv(data.frame(exposure=exp_names, weight=as.numeric(weights)), weights_path, row.names=FALSE)
write.csv(data.frame(confounder=conf_names, beta=as.numeric(beta_conf)), beta_conf_path, row.names=FALSE)
write.csv(
  data.frame(
    key=c("psi", "direction", "gwqs_version"),
    value=c(as.character(psi), ifelse(b1_pos, "positive", "negative"), as.character(utils::packageVersion("gWQS")))
  ),
  meta_path,
  row.names=FALSE
)
"""

    with tempfile.TemporaryDirectory(prefix="deepmix_wqs_") as td:
        td_path = Path(td)
        dtr_path = td_path / "train.csv"
        dte_path = td_path / "test.csv"
        pred_tr_path = td_path / "pred_train.csv"
        pred_te_path = td_path / "pred_test.csv"
        weights_path = td_path / "weights.csv"
        beta_conf_path = td_path / "beta_confounder.csv"
        meta_path = td_path / "meta.csv"
        r_path = td_path / "run_wqs.R"

        dtr.to_csv(dtr_path, index=False)
        dte.to_csv(dte_path, index=False)
        r_path.write_text(script, encoding="utf-8")
        b1_pos = 1 if d == "positive" else 0
        cmd = [
            str(rscript_bin),
            str(r_path),
            str(dtr_path),
            str(dte_path),
            str(int(q_bins)),
            str(int(b_iter)),
            str(float(validation_frac)),
            str(int(b1_pos)),
            str(int(rh)),
            str(int(seed)),
            str(pred_tr_path),
            str(pred_te_path),
            str(weights_path),
            str(beta_conf_path),
            str(meta_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=_r_subprocess_env())
        if proc.returncode != 0:
            msg = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"WQS (R/gWQS) failed: {msg}")

        pred_tr = pd.read_csv(pred_tr_path)["pred"].to_numpy(dtype=float)
        pred_te = pd.read_csv(pred_te_path)["pred"].to_numpy(dtype=float)
        if pred_tr.shape[0] != Xtr2.shape[0]:
            raise RuntimeError(f"WQS train prediction length mismatch: expected {Xtr2.shape[0]}, got {pred_tr.shape[0]}")
        if pred_te.shape[0] != Xte2.shape[0]:
            raise RuntimeError(f"WQS test prediction length mismatch: expected {Xte2.shape[0]}, got {pred_te.shape[0]}")

        weights_df = pd.read_csv(weights_path)
        beta_conf_df = pd.read_csv(beta_conf_path)
        meta_df = pd.read_csv(meta_path)
        meta_map = {str(r["key"]): str(r["value"]) for _, r in meta_df.iterrows()}
        psi = float(meta_map.get("psi", "nan"))
        w = weights_df["weight"].to_numpy(dtype=float)
        beta_exp = w * psi if np.isfinite(psi) else np.full_like(w, np.nan)
        return {
            "pred_train": pred_tr,
            "pred_test": pred_te,
            "weights": w,
            "beta_exposures": beta_exp,
            "beta_confounders": beta_conf_df["beta"].to_numpy(dtype=float),
            "psi": psi,
            "direction": str(meta_map.get("direction", d)),
            "gwqs_version": str(meta_map.get("gwqs_version", "")),
        }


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
        proc = subprocess.run(cmd, capture_output=True, text=True, env=_r_subprocess_env())
        if proc.returncode != 0:
            msg = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"BQMR bayesQR (R) failed: {msg}")

        pred = pd.read_csv(out_path)["pred"].to_numpy(dtype=float)
        if pred.shape[0] != feats_te.shape[0]:
            raise RuntimeError(
                f"BQMR bayes prediction length mismatch: expected {feats_te.shape[0]}, got {pred.shape[0]}"
            )
        return pred
