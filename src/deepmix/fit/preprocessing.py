from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import pandas as pd
except ModuleNotFoundError as e:  # pragma: no cover
    raise ModuleNotFoundError(
        "deepmix.fit requires pandas. Install with `pip install -e '.[data]'`."
    ) from e


def _mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    return float(np.mean((y_true - y_pred) ** 2))


def _weighted_mse(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray | None) -> float:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if w is None:
        return _mse(y_true, y_pred)
    ww = np.asarray(w, dtype=float).reshape(-1)
    if ww.shape[0] != y_true.shape[0]:
        raise ValueError(f"weight length mismatch: y has {y_true.shape[0]}, w has {ww.shape[0]}")
    ww = np.clip(ww, a_min=1e-12, a_max=None)
    return float(np.sum(ww * (y_true - y_pred) ** 2) / np.sum(ww))


def _split_train_val(n: int, *, val_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if n <= 1 or val_frac <= 0.0:
        return np.arange(n), np.array([], dtype=int)
    n_val = int(round(float(val_frac) * n))
    n_val = max(1, min(n - 1, n_val))
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    return tr_idx, val_idx


def _kfold_indices(n: int, *, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    if n <= 1:
        raise ValueError("n must be > 1 for k-fold CV")
    k = max(2, min(int(n_folds), n))
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(k):
        va = folds[i]
        tr_parts = [folds[j] for j in range(k) if j != i]
        tr = np.concatenate(tr_parts) if tr_parts else np.array([], dtype=int)
        out.append((tr, va))
    return out


def _clip_by_train_quantiles(
    train: np.ndarray,
    test: np.ndarray,
    *,
    tail: float,
) -> tuple[np.ndarray, np.ndarray]:
    if tail <= 0.0:
        return train, test
    lo = np.quantile(train, float(tail), axis=0)
    hi = np.quantile(train, 1.0 - float(tail), axis=0)
    return np.clip(train, lo, hi), np.clip(test, lo, hi)


def _apply_exposure_preprocess(
    Xtr: np.ndarray,
    Xte: np.ndarray,
    *,
    winsorize_tail: float,
    log1p: bool,
) -> tuple[np.ndarray, np.ndarray]:
    Xtr2, Xte2 = np.asarray(Xtr, dtype=float).copy(), np.asarray(Xte, dtype=float).copy()
    Xtr2, Xte2 = _clip_by_train_quantiles(Xtr2, Xte2, tail=float(winsorize_tail))
    if log1p:
        Xtr2 = np.log1p(np.clip(Xtr2, a_min=0.0, a_max=None))
        Xte2 = np.log1p(np.clip(Xte2, a_min=0.0, a_max=None))
    return Xtr2, Xte2


def _fit_quantile_binner(X: np.ndarray, n_bins: int) -> list[np.ndarray]:
    if int(n_bins) <= 1:
        return [np.array([], dtype=float) for _ in range(X.shape[1])]
    qs = np.linspace(0.0, 1.0, int(n_bins) + 1)[1:-1]
    edges: list[np.ndarray] = []
    for j in range(X.shape[1]):
        e = np.quantile(X[:, j], qs)
        edges.append(np.unique(np.asarray(e, dtype=float)))
    return edges


def _apply_quantile_binner(X: np.ndarray, edges_by_col: list[np.ndarray], n_bins: int) -> np.ndarray:
    out = np.empty_like(np.asarray(X, dtype=float))
    for j, edges in enumerate(edges_by_col):
        q = np.digitize(X[:, j], edges, right=True).astype(float)
        if int(n_bins) > 1:
            q = np.clip(q, 0.0, float(int(n_bins) - 1))
        out[:, j] = q
    return out


def _prepare_sample_weights(
    wtr_raw: np.ndarray | None,
    wte_raw: np.ndarray | None,
    *,
    clip_tail: float,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if wtr_raw is None or wte_raw is None:
        return None, None
    wtr = np.asarray(wtr_raw, dtype=float).reshape(-1)
    wte = np.asarray(wte_raw, dtype=float).reshape(-1)
    if float(clip_tail) > 0.0:
        lo = float(np.quantile(wtr, float(clip_tail)))
        hi = float(np.quantile(wtr, 1.0 - float(clip_tail)))
        wtr = np.clip(wtr, lo, hi)
        wte = np.clip(wte, lo, hi)
    scale = float(np.mean(wtr))
    if scale <= 0:
        return None, None
    wtr = wtr / scale
    wte = wte / scale
    return wtr, wte


def _load_descriptor_matrix(
    *,
    path: Path,
    exposures: list[str],
    id_col: str,
    descriptor_cols: list[str] | None,
) -> tuple[np.ndarray, list[str]]:
    """
    Load per-exposure static descriptor matrix aligned to exposure order.
    """
    df = pd.read_csv(Path(path))
    if id_col not in df.columns:
        raise ValueError(f"descriptor id column {id_col!r} not found in {path}")
    if descriptor_cols:
        cols = [c for c in descriptor_cols if c in df.columns]
        if len(cols) != len(descriptor_cols):
            missing = [c for c in descriptor_cols if c not in df.columns]
            raise ValueError(f"Missing descriptor columns in {path}: {missing}")
    else:
        cols = [c for c in df.columns if c != id_col]
    if not cols:
        raise ValueError("No descriptor columns selected")
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[id_col] + cols).copy()
    dfi = df.set_index(id_col)
    missing_exposures = [e for e in exposures if e not in dfi.index]
    if missing_exposures:
        raise ValueError(f"Descriptor rows missing for exposures: {missing_exposures}")
    arr = dfi.loc[exposures, cols].to_numpy(dtype=float)
    # Standardize descriptor columns for stable optimization.
    mu = arr.mean(axis=0, keepdims=True)
    sd = arr.std(axis=0, keepdims=True) + 1e-12
    arr = (arr - mu) / sd
    return arr.astype(float), [str(c) for c in cols]


def _resolve_dataframe(path: Path) -> "pd.DataFrame":
    path = Path(path)
    suf = path.suffix.lower()
    if suf == ".csv":
        return pd.read_csv(path)
    if suf in (".parquet", ".pq"):
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported input format: {path} (use .csv or .parquet)")


def _to_numeric_frame(df: "pd.DataFrame", cols: list[str]) -> "pd.DataFrame":
    out = df.loc[:, cols].copy()
    for c in cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mean) / self.std


def _fit_standardizer(X: np.ndarray) -> Standardizer:
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-12
    return Standardizer(mean=mean, std=std)
