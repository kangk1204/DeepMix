"""
External tabular-regression datasets for benchmarking DeepMix as a
general-purpose tabular regressor (outside the mixture-analysis use case).

Included (all fetchable via sklearn or pre-packaged):
  * california_housing  (n≈20640, p=8)
  * diabetes            (n=442, p=10)
  * wine_quality_red    (n=1599, p=11; fetched from UCI via sklearn)
  * abalone             (n=4177, p=7; age regression; fetched from OpenML)

All functions return a dict:
  {"X": (n,p) array, "y": (n,) array, "names": [...], "name": str,
   "task": "regression", "target": str}

Plus a train/test split helper that pads with dummy covariates (zeros)
so the DeepMix API (which expects covariates) can be reused without
modification.
"""

from __future__ import annotations

import numpy as np


def _standardize(X: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd


def load_california_housing() -> dict:
    from sklearn.datasets import fetch_california_housing

    d = fetch_california_housing()
    X = d.data.astype(float)
    y = d.target.astype(float)
    return {
        "X": _standardize(X),
        "y": y,
        "names": list(d.feature_names),
        "name": "california_housing",
        "task": "regression",
        "target": "median_house_value",
    }


def load_diabetes() -> dict:
    from sklearn.datasets import load_diabetes as _ld

    d = _ld()
    X = d.data.astype(float)
    y = d.target.astype(float)
    return {
        "X": _standardize(X),
        "y": y,
        "names": list(d.feature_names),
        "name": "diabetes",
        "task": "regression",
        "target": "disease_progression",
    }


def load_wine_quality_red() -> dict:
    """UCI wine quality (red) — use OpenML fallback."""
    from sklearn.datasets import fetch_openml

    d = fetch_openml("wine-quality-red", version=1, as_frame=False, parser="auto")
    X = np.asarray(d.data, dtype=float)
    y = np.asarray(d.target, dtype=float)
    return {
        "X": _standardize(X),
        "y": y,
        "names": list(d.feature_names),
        "name": "wine_quality_red",
        "task": "regression",
        "target": "quality",
    }


def load_abalone() -> dict:
    """UCI abalone via OpenML. First column ('Sex') is categorical, encoded as int."""
    from sklearn.datasets import fetch_openml

    d = fetch_openml("abalone", version=1, as_frame=True, parser="auto")
    df = d.frame.copy()
    target_col = "Class_number_of_rings" if "Class_number_of_rings" in df.columns else "Rings"
    y = df[target_col].values.astype(float)
    X_df = df.drop(columns=[target_col])
    # Encode sex F/I/M -> 0/1/2
    if "Sex" in X_df.columns:
        X_df["Sex"] = X_df["Sex"].map({"F": 0.0, "I": 1.0, "M": 2.0}).astype(float)
    X = X_df.values.astype(float)
    return {
        "X": _standardize(X),
        "y": y,
        "names": list(X_df.columns),
        "name": "abalone",
        "task": "regression",
        "target": "rings",
    }


def load_concrete() -> dict:
    """UCI Concrete Compressive Strength — classic mixture-regression benchmark.

    n=1030, p=8. Features are mass per m³ of cement, blast furnace slag, fly ash,
    water, superplasticizer, coarse aggregate, fine aggregate, plus age (days).
    Target: compressive strength (MPa). Widely cited in mixture-experiment
    and regression-benchmark literature (Yeh, I-C, 1998).
    """
    from sklearn.datasets import fetch_openml

    d = fetch_openml("Concrete_Data", version=1, as_frame=True, parser="auto")
    df = d.frame.copy()
    # OpenML column names are verbose; match by substring.
    target_col = next(
        (c for c in df.columns if "compressive" in c.lower() or "strength" in c.lower()),
        df.columns[-1],
    )
    y = df[target_col].values.astype(float)
    X_df = df.drop(columns=[target_col])
    X = X_df.values.astype(float)
    # Shorten verbose OpenML column names for plotting.
    short_names = [
        c.split("(")[0].strip().replace(" ", "_").lower() for c in X_df.columns
    ]
    return {
        "X": _standardize(X),
        "y": y,
        "names": short_names,
        "name": "concrete",
        "task": "regression",
        "target": "compressive_strength_MPa",
    }


def load_energy_efficiency() -> dict:
    """UCI Energy Efficiency — building envelope features → heating load (Y1).

    n=768, p=8. Directly relevant to built-environment / indoor air quality
    adjacent analyses (Tsanas & Xifara 2012). Target Y1 = Heating Load (kWh/m²).
    Target Y2 (Cooling Load) is discarded to keep a single regression outcome.
    """
    from sklearn.datasets import fetch_openml

    d = fetch_openml("energy-efficiency", version=1, as_frame=True, parser="auto")
    df = d.frame.copy()
    # Some OpenML snapshots name the heating target "Y1" or
    # "Heating_Load"; support both.
    target_candidates = ["Y1", "Heating_Load", "heating_load", "Heating Load"]
    target_col = next((c for c in target_candidates if c in df.columns), None)
    if target_col is None:
        target_col = d.target_names[0]
    y = df[target_col].values.astype(float)
    # Drop the cooling-load column if present (secondary target)
    drop_cols = [target_col]
    for extra in ("Y2", "Cooling_Load", "cooling_load", "Cooling Load"):
        if extra in df.columns:
            drop_cols.append(extra)
    X_df = df.drop(columns=drop_cols)
    X = X_df.values.astype(float)
    return {
        "X": _standardize(X),
        "y": y,
        "names": list(X_df.columns),
        "name": "energy_efficiency",
        "task": "regression",
        "target": "heating_load_kWhm2",
    }


def load_airfoil_self_noise() -> dict:
    """NASA airfoil self-noise — physical feature mixture → noise level.

    n=1503, p=5 (frequency, angle of attack, chord length, free-stream velocity,
    suction side displacement thickness). Target: scaled sound pressure level.
    Commonly used in tabular regression benchmarks (Brooks, Pope & Marcolini
    1989; UCI). Exposure-mixture-adjacent in the sense that the target is
    a function of interacting physical features.
    """
    from sklearn.datasets import fetch_openml

    d = fetch_openml("airfoil_self_noise", version=1, as_frame=True, parser="auto")
    df = d.frame.copy()
    target_candidates = [
        "Scaled.sound.pressure.level", "scaled_sound_pressure_level",
        "ScaledSoundPressureLevel",
    ]
    target_col = next((c for c in target_candidates if c in df.columns), df.columns[-1])
    y = df[target_col].values.astype(float)
    X_df = df.drop(columns=[target_col])
    X = X_df.values.astype(float)
    return {
        "X": _standardize(X),
        "y": y,
        "names": list(X_df.columns),
        "name": "airfoil_self_noise",
        "task": "regression",
        "target": "sound_pressure_dB",
    }


DATASET_REGISTRY: dict[str, callable] = {
    "california_housing": load_california_housing,
    "diabetes": load_diabetes,
    "wine_quality_red": load_wine_quality_red,
    "abalone": load_abalone,
    # Env-tox / mixture analysis adjacent (added v8)
    "concrete": load_concrete,
    "energy_efficiency": load_energy_efficiency,
    "airfoil_self_noise": load_airfoil_self_noise,
}


def prepare_splits(
    dataset: dict,
    seed: int = 0,
    test_frac: float = 0.2,
    refit_standardize: bool = True,
) -> dict:
    """Split dataset into train/test, return arrays + zero-covariate placeholder.

    If ``refit_standardize`` (default), standardization is re-fit on the
    training split to avoid test-set statistics leakage. The loaders
    (``load_california_housing`` etc.) pre-standardize the full dataset,
    which we undo and refit here for a clean train/test boundary.
    """
    X = dataset["X"].astype(np.float32)
    y = dataset["y"].astype(np.float32)
    n = len(X)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_te = int(round(test_frac * n))
    te_idx = perm[:n_te]
    tr_idx = perm[n_te:]

    X_tr = X[tr_idx]
    X_te = X[te_idx]

    if refit_standardize:
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-12, 1.0, sd)
        X_tr = (X_tr - mu) / sd
        X_te = (X_te - mu) / sd  # Use TRAIN mu/sd on test

    # Placeholder covariate (single zero column) so DeepMix API (which uses
    # covariate tokens) has something to consume.
    C_train = np.zeros((len(tr_idx), 1), dtype=np.float32)
    C_test = np.zeros((len(te_idx), 1), dtype=np.float32)
    return {
        "train": {"X": X_tr, "y": y[tr_idx], "C": C_train},
        "test": {"X": X_te, "y": y[te_idx], "C": C_test},
        "names": dataset["names"],
        "name": dataset["name"],
        "p": X_tr.shape[1],
        "q": 1,
        "task": dataset["task"],
    }
