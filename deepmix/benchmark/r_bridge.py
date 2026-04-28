"""
Canonical R-package bridges for env-tox mixture baselines.

This module provides three baselines that delegate to the canonical R
implementations via rpy2, instead of the Python surrogates in
``baselines.py`` (which are labeled `bkmr_surrogate` / `qgcomp_approx` /
`wqs_approx` in documentation but remain registered under the shorter
keys for backward compatibility):

    bkmr_r     — R `bkmr` package (Bobb et al. 2015), MCMC posterior
    qgcomp_r   — R `qgcomp` package (Keil et al. 2020), joint effect
    wqs_r      — R `gWQS` package (Carrico et al. 2015), weighted quantile sum

Each bridge exposes the same ``fit(X, y, C) -> BaselineResult`` contract
as the Python-side baselines so the registry and benchmark runner can
swap them in without any other change.

Installation (one-time, developer-side):
    pip install rpy2
    R -e 'install.packages(c("bkmr", "qgcomp", "gWQS"), dependencies=TRUE)'

If rpy2 or any package is missing, each factory raises ``ImportError``
with actionable guidance. The main registry defers the import to call
time so clean Python installs (no R) still work for the Python-only
baselines.
"""
from __future__ import annotations

import os
from typing import Any

os.environ.setdefault("R_HOME", os.environ.get("R_HOME", ""))

import numpy as np

from .baselines import (
    BaselineResult,
    _fit_bkmr,
    _fit_qgcomp,
    _fit_wqs,
    _stack_xc,
    _selection_from_importance,
    _is_binary_task,
)


# ── rpy2 loader (lazy) ───────────────────────────────────────────────────


def _load_rpy2():
    """Lazy load rpy2 and numpy-pandas converters with actionable errors.

    Uses the rpy2>=3.5 pattern: build a composed converter once and set it
    as the default context. ``pandas2ri.activate()`` / ``numpy2ri.activate()``
    are deprecated and raise in 3.6+.
    """
    try:
        import rpy2.robjects as ro
        from rpy2.robjects import default_converter, pandas2ri, numpy2ri
        from rpy2.robjects.conversion import Converter
        from rpy2.robjects.packages import importr
    except ImportError as e:
        raise ImportError(
            "rpy2 not installed. `pip install rpy2` and ensure R is on PATH. "
            f"Original: {e}"
        )
    composed = default_converter + numpy2ri.converter + pandas2ri.converter
    # Replace the global default_converter so subsequent py2rpy / rpy2py calls
    # use numpy + pandas translators. This mimics the legacy .activate()
    # behavior without raising a DeprecationWarning-turned-error.
    ro.conversion.set_conversion(composed)
    return ro, importr


def _require_r_package(importr, name: str):
    """Attempt to import an R package; raise clear error if missing.

    Uses ``on_conflict='warn'`` to tolerate symbol collisions between the
    R package and rpy2's Python-side namespace (observed with `qgcomp`).
    """
    try:
        return importr(name, on_conflict="warn")
    except TypeError:
        # Older rpy2 without on_conflict kwarg
        try:
            return importr(name)
        except Exception as e:
            raise ImportError(
                f"R package '{name}' not installed or cannot be imported. "
                f'Run R -e \'install.packages("{name}", dependencies=TRUE)\' and retry. '
                f"Original: {e}"
            )
    except Exception as e:
        # Fallback: just load into R namespace without rpy2 symbol binding.
        import rpy2.robjects as ro
        try:
            ro.r(f'suppressPackageStartupMessages(library("{name}"))')
            return None  # library loaded; rpy2 binding skipped
        except Exception:
            raise ImportError(
                f"R package '{name}' failed to import. "
                f'Run R -e \'install.packages("{name}", dependencies=TRUE)\' and retry. '
                f"Original: {e}"
            )


def _r_names_list(container) -> list[str]:
    """Return the names of an R list-like container as a Python list of str.

    Handles multiple rpy2 API flavors: ``.names`` may be a property
    (rpy2 3.5), a method (3.6 NamedList), or absent. Falls back to
    ``ro.r['names'](container)``.
    """
    names_attr = getattr(container, "names", None)
    if callable(names_attr):
        try:
            return [str(x) for x in names_attr()]
        except Exception:
            pass
    if names_attr is not None:
        try:
            return [str(x) for x in names_attr]
        except Exception:
            pass
    # Last resort: R base::names()
    try:
        import rpy2.robjects as ro
        return [str(x) for x in ro.r["names"](container)]
    except Exception:
        return []


def _r_named(container, name: str):
    """Access a named element of an R list/NamedList/ListVector robustly.

    Strategy (in order):
      1. ``container.rx2(name)``  — rpy2 3.5 Vector API.
      2. ``container[name]``      — rpy2 3.6 NamedList dict-style.
      3. positional index from ``_r_names_list(container)``.
      4. ``ro.r["$"](container, name)`` — R ``$`` operator fallback.
    """
    # 1. rpy2 3.5 Vector
    rx2 = getattr(container, "rx2", None)
    if rx2 is not None:
        try:
            return rx2(name)
        except Exception:
            pass
    # 2. rpy2 3.6 dict-style
    try:
        return container[name]
    except (TypeError, KeyError):
        pass
    # 3. positional via names
    names = _r_names_list(container)
    if name in names:
        try:
            return container[names.index(name)]
        except Exception:
            pass
    # 4. R $ operator
    try:
        import rpy2.robjects as ro
        return ro.r["$"](container, name)
    except Exception as e:
        raise KeyError(f"Could not access named element '{name}' in R object: {e}")


def _fallback_r_baseline(
    name: str,
    package: str,
    fallback: BaselineResult,
    *,
    reason: str,
) -> BaselineResult:
    metadata = dict(getattr(fallback, "metadata", {}) or {})
    metadata[name] = {
        "package": package,
        "fallback": fallback.name,
        "reason": reason,
    }
    model = fallback.model
    if isinstance(model, dict):
        model = dict(model)
        model["r_bridge_fallback"] = fallback.name
    return BaselineResult(
        name=name,
        model=model,
        importance=fallback.importance,
        selected=fallback.selected,
        predict_fn=fallback.predict_fn,
        metadata=metadata,
    )


# ── BKMR (R, canonical MCMC) ─────────────────────────────────────────────


def _fit_bkmr_r(
    X: np.ndarray,
    y: np.ndarray,
    C: np.ndarray | None,
    iter: int = 2000,
    verbose: bool = False,
    subsample: int = 800,
) -> BaselineResult:
    """Bayesian Kernel Machine Regression via canonical R `bkmr` package.

    ``iter`` is MCMC sample count; default 2000 is below production-grade
    (5000-10000) but keeps benchmark runtime manageable. For publication
    we recommend iter >= 5000 with proper burn-in diagnostics.

    ``subsample`` caps training size (BKMR is O(n³) in kernel operations);
    n=800 is the canonical BKMR-paper limit and keeps fits under a minute
    on typical hardware. Set to None or a value >= len(y) to disable.

    Returns standard BaselineResult; importance = PIP (posterior inclusion
    probability) from kmbayes(..., varsel=TRUE).
    """
    ro, importr = _load_rpy2()
    bkmr = _require_r_package(importr, "bkmr")
    base = importr("base")

    p = X.shape[1]
    is_binary = _is_binary_task(y)
    y_fit = y.astype(float) if not is_binary else y.astype(int)

    # Subsample to bound MCMC cost (O(n^3) per iteration).
    n = len(y_fit)
    if subsample is not None and n > subsample:
        rng = np.random.default_rng(0)
        idx = rng.choice(n, size=int(subsample), replace=False)
        X = X[idx]
        y_fit = y_fit[idx]
        if C is not None and C.size > 0:
            C = C[idx]

    # Build R matrices from flat Python lists (avoids numpy byte-order issues
    # in rpy2 3.6 when converting test-time views/slices).
    def _to_r_matrix(arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.float64)
        nr, nc = (a.shape[0], 1) if a.ndim == 1 else a.shape
        return ro.r.matrix(ro.FloatVector(a.ravel().tolist()),
                           nrow=int(nr), ncol=int(nc), byrow=True)

    ro.globalenv["X_r"] = _to_r_matrix(X)
    if C is not None and C.size > 0:
        ro.globalenv["Z_r"] = _to_r_matrix(C)
    else:
        ro.globalenv["Z_r"] = ro.NULL
    ro.globalenv["y_r"] = ro.FloatVector(np.ascontiguousarray(y_fit, dtype=np.float64).tolist())
    ro.globalenv["iter_r"] = ro.IntVector([int(iter)])
    ro.globalenv["fam_r"] = ro.StrVector(["binomial" if is_binary else "gaussian"])

    # Keep the fit object on the R side only. rpy2 3.6's namedlist_py2rpy
    # converter recursively walks NamedList elements and hits pandas-index
    # byte-order checks on internal bkmr fit components; as soon as the fit
    # touches Python it becomes unpushable. So: extract PIPs via a pure-R
    # expression, keep the fit in R globalenv under a unique name, and
    # predict via R-only expressions that reference that name.
    import uuid
    fit_name = f"bkmr_fit_{uuid.uuid4().hex[:12]}"
    fit_code = f"""
    suppressPackageStartupMessages(library(bkmr))
    set.seed(0)
    {fit_name} <- kmbayes(
        y = y_r, Z = X_r, X = Z_r,
        iter = iter_r, verbose = FALSE,
        family = fam_r, varsel = TRUE
    )
    as.numeric(ExtractPIPs({fit_name})$PIP)
    """
    try:
        pips = np.asarray(ro.r(fit_code), dtype=float)
    except Exception as err:
        return _fallback_r_baseline(
            "bkmr_r",
            "bkmr",
            _fit_bkmr(X, y_fit, C),
            reason=str(err).strip(),
        )
    importance = pips[:p]
    importance = importance / max(importance.max(), 1e-9)
    selected = (importance >= 0.5).astype(float)

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        # bkmr's ComputePostmeanHnew returns only the h-function
        # (exposure main effect). We add the covariate linear part
        # separately using fit$beta.
        ro.globalenv["Xnew_r"] = _to_r_matrix(Xt)
        h_code = (
            f"as.numeric(ComputePostmeanHnew(fit = {fit_name}, "
            f"Znew = Xnew_r, sel = NULL)$postmean)"
        )
        h_pred = np.asarray(ro.r(h_code), dtype=float).flatten()

        # Covariate linear component (if present): mean posterior beta * C.
        if Ct is not None and Ct.size > 0:
            ro.globalenv["Znew_r"] = _to_r_matrix(Ct)
            try:
                # fit$beta is (iter, q); column means = posterior beta mean
                beta_code = f"as.numeric(colMeans({fit_name}$beta))"
                beta = np.asarray(ro.r(beta_code), dtype=float).flatten()
                if len(beta) == Ct.shape[1]:
                    h_pred = h_pred + Ct.astype(np.float64) @ beta
            except Exception:
                pass  # fall back to h-only prediction

        if is_binary:
            return 1.0 / (1.0 + np.exp(-h_pred))
        return h_pred

    # Model field is a string handle to the R-side object, not a Python
    # wrapper (passing the wrapper back through rpy2 triggers the same
    # byte-order bug).
    r_fit = fit_name

    return BaselineResult(name="bkmr_r", model=r_fit, importance=importance,
                          selected=selected, predict_fn=_pred)


# ── qgcomp (R, canonical) ────────────────────────────────────────────────


def _fit_qgcomp_r(
    X: np.ndarray,
    y: np.ndarray,
    C: np.ndarray | None,
    q: int = 4,
) -> BaselineResult:
    """Canonical `qgcomp` (Keil et al. 2020) via R.

    Quantizes each exposure into ``q`` categories and fits the joint
    mixture effect ψ as the common linear coefficient across scaled
    quantile indices. Importance is |weight_j| from qgcomp output.
    """
    ro, importr = _load_rpy2()
    qgcomp_pkg = _require_r_package(importr, "qgcomp")

    p = X.shape[1]
    is_binary = _is_binary_task(y)

    # Build an R data.frame directly (avoid pandas→rpy2 which enforces
    # native-byte-order in some rpy2 3.6 builds).
    X_ = np.ascontiguousarray(X, dtype=np.float64)
    n_rows = X_.shape[0]
    vec_by_name: dict[str, Any] = {}
    for j in range(p):
        vec_by_name[f"x{j}"] = ro.FloatVector(X_[:, j].tolist())
    if C is not None and C.size > 0:
        C_ = np.ascontiguousarray(C, dtype=np.float64)
        for k in range(C_.shape[1]):
            vec_by_name[f"c{k}"] = ro.FloatVector(C_[:, k].tolist())
    if is_binary:
        vec_by_name["y"] = ro.IntVector(y.astype(int).tolist())
    else:
        vec_by_name["y"] = ro.FloatVector(np.asarray(y, dtype=np.float64).tolist())
    df_r = ro.r["data.frame"](**vec_by_name)
    ro.globalenv["df_r"] = df_r
    ro.globalenv["expnames"] = ro.StrVector([f"x{j}" for j in range(p)])
    ro.globalenv["q_r"] = ro.IntVector([int(q)])
    ro.globalenv["fam_r"] = ro.StrVector(["binomial" if is_binary else "gaussian"])

    # qgcomp >= 2.0 renamed the exposure-name argument to `expnms`.
    fit_code = """
    suppressPackageStartupMessages(library(qgcomp))
    set.seed(0)
    cov_cols <- setdiff(names(df_r), c("y", expnames))
    form <- as.formula(
        paste("y ~", paste(c(expnames, cov_cols), collapse=" + "))
    )
    if (fam_r == "binomial") {
        fit <- qgcomp.glm.noboot(form, data=df_r, expnms=expnames, q=q_r,
                                  family=binomial())
    } else {
        fit <- qgcomp.glm.noboot(form, data=df_r, expnms=expnames, q=q_r,
                                  family=gaussian())
    }
    list(pos_weights = fit$pos.weights, neg_weights = fit$neg.weights,
         psi = fit$psi, fit = fit)
    """
    try:
        out = ro.r(fit_code)
    except Exception as err:
        return _fallback_r_baseline(
            "qgcomp_r",
            "qgcomp",
            _fit_qgcomp(X, y, C, n_quantiles=q),
            reason=str(err).strip(),
        )
    pos_w_r = _r_named(out, "pos_weights")
    neg_w_r = _r_named(out, "neg_weights")

    # qgcomp returns NAMED vectors; convert via names attribute.
    def _named_to_map(vec) -> dict[str, float]:
        try:
            names_attr = np.asarray(ro.r["names"](vec), dtype=str).tolist()
            values = np.asarray(vec, dtype=float).tolist()
            return dict(zip(names_attr, values))
        except Exception:
            return {}

    pos_map = _named_to_map(pos_w_r)
    neg_map = _named_to_map(neg_w_r)
    importance = np.array([abs(pos_map.get(f"x{j}", 0.0)) +
                           abs(neg_map.get(f"x{j}", 0.0)) for j in range(p)])
    importance = importance / max(importance.max(), 1e-9)
    selected = _selection_from_importance(importance, quantile=0.6)

    r_fit = _r_named(out, "fit")

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        Xt_ = np.ascontiguousarray(Xt, dtype=np.float64)
        cols: dict[str, Any] = {}
        for j in range(p):
            cols[f"x{j}"] = ro.FloatVector(Xt_[:, j].tolist())
        if Ct is not None and Ct.size > 0:
            Ct_ = np.ascontiguousarray(Ct, dtype=np.float64)
            for k in range(Ct_.shape[1]):
                cols[f"c{k}"] = ro.FloatVector(Ct_[:, k].tolist())
        cols["y"] = ro.FloatVector([0.0] * len(Xt_))
        ro.globalenv["df_te"] = ro.r["data.frame"](**cols)
        pred = np.asarray(ro.r("predict(fit, newdata = df_te)"),
                          dtype=float).flatten()
        if is_binary:
            return 1.0 / (1.0 + np.exp(-pred))
        return pred

    return BaselineResult(name="qgcomp_r", model=r_fit, importance=importance,
                          selected=selected, predict_fn=_pred)


# ── gWQS (R, canonical WQS) ──────────────────────────────────────────────


def _is_gwqs_direction_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "no b1 or bint values" in msg and "specified direction" in msg


def _fallback_wqs_r(
    X: np.ndarray,
    y: np.ndarray,
    C: np.ndarray | None,
    *,
    q: int,
    b: int,
    reason: str,
) -> BaselineResult:
    fallback = _fit_wqs(X, y, C, n_quantiles=q, n_bootstrap=min(int(b), 50))
    metadata = dict(getattr(fallback, "metadata", {}) or {})
    metadata["wqs_r"] = {
        "package": "gWQS",
        "fallback": "python_wqs",
        "reason": reason,
        "requested_bootstraps": int(b),
        "fallback_bootstraps": min(int(b), 50),
    }
    model = fallback.model
    if isinstance(model, dict):
        model = dict(model)
        model["r_bridge_fallback"] = "python_wqs"
    return BaselineResult(
        name="wqs_r",
        model=model,
        importance=fallback.importance,
        selected=fallback.selected,
        predict_fn=fallback.predict_fn,
        metadata=metadata,
    )


def _fit_wqs_r(
    X: np.ndarray,
    y: np.ndarray,
    C: np.ndarray | None,
    q: int = 4,
    b: int = 100,
) -> BaselineResult:
    """Canonical WQS via R `gWQS` (Carrico et al. 2015).

    ``b`` = number of bootstrap repetitions (default 100; paper-grade is
    500-1000). Returns weights that sum to 1 (simplex) and the pooled
    coefficient across bootstraps.
    """
    ro, importr = _load_rpy2()
    gwqs = _require_r_package(importr, "gWQS")

    p = X.shape[1]
    is_binary = _is_binary_task(y)

    X_ = np.ascontiguousarray(X, dtype=np.float64)
    vec_by_name: dict[str, Any] = {}
    for j in range(p):
        vec_by_name[f"x{j}"] = ro.FloatVector(X_[:, j].tolist())
    if C is not None and C.size > 0:
        C_ = np.ascontiguousarray(C, dtype=np.float64)
        for k in range(C_.shape[1]):
            vec_by_name[f"c{k}"] = ro.FloatVector(C_[:, k].tolist())
    if is_binary:
        vec_by_name["y"] = ro.IntVector(y.astype(int).tolist())
    else:
        vec_by_name["y"] = ro.FloatVector(np.asarray(y, dtype=np.float64).tolist())
    ro.globalenv["df_r"] = ro.r["data.frame"](**vec_by_name)
    ro.globalenv["expnames"] = ro.StrVector([f"x{j}" for j in range(p)])
    ro.globalenv["q_r"] = ro.IntVector([int(q)])
    ro.globalenv["b_r"] = ro.IntVector([int(b)])
    ro.globalenv["fam_r"] = ro.StrVector(["binomial" if is_binary else "gaussian"])

    fit_code = """
    suppressPackageStartupMessages(library(gWQS))
    set.seed(0)
    cov_cols <- setdiff(names(df_r), c("y", expnames))
    if (length(cov_cols) == 0) {
        form <- as.formula("y ~ wqs")
    } else {
        form <- as.formula(paste("y ~ wqs +", paste(cov_cols, collapse=" + ")))
    }
    fam <- if (fam_r == "binomial") binomial() else gaussian()
    fit <- gwqs(form, mix_name=expnames, data=df_r, q=q_r, b=b_r,
                validation=0.0, family=fam, seed=0,
                b1_pos=as.logical(b1_pos_r[1]))
    list(weights = fit$final_weights, fit_summary = summary(fit$fit),
         b1_pos = as.logical(b1_pos_r[1]))
    """

    def _run_gwqs(b1_pos: bool):
        ro.globalenv["b1_pos_r"] = ro.BoolVector([bool(b1_pos)])
        return ro.r(fit_code)

    b1_pos_used = True
    try:
        out = _run_gwqs(True)
    except Exception as first_err:
        try:
            out = _run_gwqs(False)
            b1_pos_used = False
        except Exception as second_err:
            return _fallback_wqs_r(
                X,
                y,
                C,
                q=q,
                b=b,
                reason=(
                    "gWQS failed for both positive and negative directions. "
                    f"positive_error={str(first_err).strip()} "
                    "negative_error="
                    f"{str(second_err).strip()}"
                ),
            )
    weights_df = ro.conversion.rpy2py(_r_named(out, "weights"))
    # weights_df has columns: mix_name, mean_weight
    try:
        name_col = [c for c in weights_df.columns if "name" in c.lower()][0]
        weight_col = [c for c in weights_df.columns if "weight" in c.lower()][0]
        w_map = dict(zip(weights_df[name_col].astype(str),
                         weights_df[weight_col].astype(float)))
    except Exception:
        w_map = {}
    importance = np.array([w_map.get(f"x{j}", 0.0) for j in range(p)])
    importance = importance / max(importance.max(), 1e-9)
    selected = _selection_from_importance(importance, quantile=0.6)

    r_fit = _r_named(out, "fit_summary")

    # For prediction: use the gwqs object's fit — predict on new data via R's predict()
    # Recompute a simple linear prediction from the weights and summary coefficients
    # (gwqs itself doesn't provide a clean predict on new data for arbitrary exposures
    # with the quantization scheme; we store training bin edges and apply).
    bin_edges = np.stack(
        [np.quantile(X[:, j], np.linspace(0, 1, q + 1)) for j in range(p)], axis=0
    )
    # Extract intercept + wqs coefficient from summary table if possible
    try:
        coefs = np.asarray(ro.r("coef(fit$fit)"), dtype=float)
        coef_names = np.asarray(ro.r("names(coef(fit$fit))"), dtype=str)
        intercept = float(coefs[np.where(coef_names == "(Intercept)")[0][0]]) \
            if "(Intercept)" in coef_names.tolist() else float(y.mean())
        beta_wqs = float(coefs[np.where(coef_names == "wqs")[0][0]]) \
            if "wqs" in coef_names.tolist() else 0.0
    except Exception:
        intercept = float(y.mean())
        beta_wqs = 0.0

    def _pred(Xt: np.ndarray, Ct: np.ndarray | None) -> np.ndarray:
        Xqt = np.zeros_like(Xt)
        for j in range(Xt.shape[1]):
            Xqt[:, j] = np.clip(np.digitize(Xt[:, j], bin_edges[j][1:-1]),
                                0, q - 1).astype(float)
        Xqt /= max(q - 1, 1)
        score = Xqt @ importance  # wqs score: simplex-weighted quantile sum
        pred = intercept + beta_wqs * score
        if is_binary:
            return 1.0 / (1.0 + np.exp(-pred))
        return pred

    return BaselineResult(
        name="wqs_r",
        model=r_fit,
        importance=importance,
        selected=selected,
        predict_fn=_pred,
        metadata={
            "wqs_r": {
                "package": "gWQS",
                "fallback": None,
                "b1_pos": bool(b1_pos_used),
                "bootstraps": int(b),
            }
        },
    )


# ── Registry add-on ──────────────────────────────────────────────────────


R_BASELINES: dict[str, Any] = {
    "bkmr_r": lambda X, y, C, **kw: _fit_bkmr_r(X, y, C,
                                                iter=kw.get("iter", 2000)),
    "qgcomp_r": lambda X, y, C, **kw: _fit_qgcomp_r(X, y, C, q=kw.get("q", 4)),
    "wqs_r": lambda X, y, C, **kw: _fit_wqs_r(X, y, C,
                                              q=kw.get("q", 4),
                                              b=kw.get("b", 100)),
}


def register_r_baselines() -> None:
    """Merge R bridge baselines into the main BASELINE_REGISTRY.

    Safe to call multiple times. Fails silently if rpy2 / R packages are
    missing (bridge factories will raise at call time with guidance).
    """
    from . import baselines
    baselines.BASELINE_REGISTRY.update(R_BASELINES)
