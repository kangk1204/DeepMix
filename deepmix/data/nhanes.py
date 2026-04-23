"""
NHANES data loader for DeepMix.

Loads pre-downloaded XPT files from 07_DeepMix data directory and
prepares exposure/covariate/outcome matrices for DeepMix training.

Supported cycles: 2015-2016, 2017-2018
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .preprocessing import log_transform, lod_impute, standardize_exposures


# ------------------------------------------------------------------
# Default file / column specs
# ------------------------------------------------------------------

def _resolve_default_data_dir() -> Path:
    """Resolve the default NHANES data directory with portability fallbacks.

    Resolution order:
      1. ``$DEEPMIX_NHANES_DIR`` environment variable (explicit user override)
      2. ``<repo root>/data/nhanes_raw``
      3. Legacy sibling-project path ``../07_DeepMix/data/nhanes_raw``
         (kept only for local-developer backwards compatibility).

    If none exists, the first candidate is still returned; ``load_nhanes``
    will raise ``FileNotFoundError`` when it tries to open the XPT files.
    """
    import os as _os

    env_override = _os.environ.get("DEEPMIX_NHANES_DIR")
    if env_override:
        return Path(env_override).expanduser().resolve()

    here = Path(__file__).parents[2]
    repo_local = (here / "data" / "nhanes_raw").resolve()
    if repo_local.exists():
        return repo_local

    sibling = (here / ".." / "07_DeepMix" / "data" / "nhanes_raw").resolve()
    return sibling


_DEFAULT_DATA_DIR = _resolve_default_data_dir()

_CYCLES = ["2015-2016", "2017-2018"]

_FILES = {
    "2015-2016": {
        "demo": "DEMO_I",
        "body": "BMX_I",
        "metals": "PBCD_I",
        "cholesterol": "TCHOL_I",
        "hba1c": "GHB_I",
    },
    "2017-2018": {
        "demo": "DEMO_J",
        "body": "BMX_J",
        "metals": "PBCD_J",
        "cholesterol": "TCHOL_J",
        "hba1c": "GHB_J",
    },
}

# Exposure columns in PBCD (blood metals): Lead, Cadmium, Total Mercury, Selenium, Manganese
_METAL_COLS = ["LBXBPB", "LBXBCD", "LBXTHG", "LBXBSE", "LBXBMN"]
_METAL_NAMES = ["Lead_Pb", "Cadmium_Cd", "Mercury_Hg", "Selenium_Se", "Manganese_Mn"]

# PLACEHOLDER LOD values (μg/dL or μg/L).
#
# IMPORTANT: These are approximate consensus values ONLY. They are NOT audited
# against NHANES cycle-specific Analytic Notes and Codebooks. For any
# publication-grade analysis you MUST:
#   1. Read the per-cycle CDC documentation:
#      https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/PBCD_J.htm
#      https://wwwn.cdc.gov/Nchs/Nhanes/2015-2016/PBCD_I.htm
#   2. Substitute the LODs from the "Data Processing and Editing" / "Analytic
#      Notes" section for each analyte and cycle.
#   3. Consider alternative imputation methods appropriate for your question
#      (e.g., multiple imputation from LOD/√2 vs LOD × 0.5 — see Helsel 2012).
#
# The values below are defaults for pipeline testing only.
_METAL_LOD = {
    "LBXBPB": 0.07,   # Lead, blood (μg/dL) — placeholder
    "LBXBCD": 0.10,   # Cadmium, blood (μg/L) — placeholder
    "LBXTHG": 0.14,   # Total mercury, blood (μg/L) — placeholder
    "LBXBSE": 30.0,   # Selenium, blood (μg/L) — placeholder
    "LBXBMN": 0.99,   # Manganese, blood (μg/L) — placeholder
}

# Covariate columns
_DEMO_COLS = {
    "RIDAGEYR": "age",
    "RIAGENDR": "sex",
    "RIDRETH3": "race",
    "INDFMPIR": "income_pir",
    "WTMEC2YR": "survey_weight",  # NHANES examination weight
}

# Outcome columns — (source_file_key, column name)
_OUTCOME_COLS = {
    "bmi": ("body", "BMXBMI"),
    "cholesterol": ("cholesterol", "LBXTC"),
    "hba1c": ("hba1c", "LBXGH"),
    # Body composition / metabolic-syndrome indicators (from BMX)
    "waist": ("body", "BMXWAIST"),
    "hip": ("body", "BMXHIP"),
    "weight": ("body", "BMXWT"),
    "arm_circumference": ("body", "BMXARMC"),
}


# ------------------------------------------------------------------
# Loader
# ------------------------------------------------------------------

def _xpt_path(data_dir: Path, cycle: str, file_code: str) -> Path:
    """Resolve XPT file path."""
    return data_dir / "raw" / "nhanes" / cycle / f"{file_code}.XPT"


def _load_xpt(path: Path) -> pd.DataFrame:
    df = pd.read_sas(path, format="xport")
    df.columns = [str(c).strip() for c in df.columns]
    if "SEQN" in df.columns:
        df["SEQN"] = pd.to_numeric(df["SEQN"], errors="coerce").astype("Int64")
    return df


def load_nhanes(
    outcome: str = "bmi",
    cycles: list[str] | None = None,
    data_dir: str | Path | None = None,
    lod_impute_method: str = "lod_sqrt2",
    log_transform_exposures: bool = True,
    standardize: bool = True,
    min_age: int = 18,
    drop_na: bool = True,
) -> dict[str, Any]:
    """
    Load and preprocess NHANES data for DeepMix analysis.

    Parameters
    ----------
    outcome : str
        One of "bmi", "cholesterol", "hba1c".
    cycles : list[str] or None
        NHANES cycles to include (default: ["2015-2016", "2017-2018"]).
    data_dir : Path or None
        Directory containing raw NHANES XPT files.
        Defaults to ../07_DeepMix/data/nhanes_raw relative to this file.
    lod_impute_method : str
        "lod_sqrt2" (LOD/√2), "zero", or "half_lod".
    log_transform_exposures : bool
    standardize : bool
    min_age : int
        Minimum age to include (default 18).
    drop_na : bool
        Drop rows with any NA in exposures/outcome/covariates.

    Returns
    -------
    dict:
        X        : (n, p) float array   — exposures
        Y        : (n,)   float array   — outcome
        C        : (n, q) float array   — covariates
        W        : (n,)   float array   — survey weights
        names    : list[str]            — exposure names
        cov_names: list[str]            — covariate names
        outcome  : str
        n, p, q  : ints
    """
    if cycles is None:
        cycles = _CYCLES
    if data_dir is None:
        data_dir = _DEFAULT_DATA_DIR
    data_dir = Path(data_dir).expanduser().resolve()

    if outcome not in _OUTCOME_COLS:
        raise ValueError(f"outcome must be one of {list(_OUTCOME_COLS)}, got {outcome!r}")

    outcome_file_key, outcome_col = _OUTCOME_COLS[outcome]

    all_dfs: list[pd.DataFrame] = []
    for cycle in cycles:
        files = _FILES[cycle]
        demo_path = _xpt_path(data_dir, cycle, files["demo"])
        metals_path = _xpt_path(data_dir, cycle, files["metals"])
        outcome_path = _xpt_path(data_dir, cycle, files[outcome_file_key])

        if not demo_path.exists() or not metals_path.exists() or not outcome_path.exists():
            print(f"  [NHANES] Skipping cycle {cycle}: missing files in {data_dir}")
            continue

        demo = _load_xpt(demo_path)
        metals = _load_xpt(metals_path)
        outcome_df = _load_xpt(outcome_path)

        # Merge on SEQN
        df = demo[["SEQN"] + list(_DEMO_COLS)].merge(
            metals[["SEQN"] + _METAL_COLS], on="SEQN", how="inner"
        ).merge(
            outcome_df[["SEQN", outcome_col]], on="SEQN", how="inner"
        )
        df["_cycle"] = cycle
        all_dfs.append(df)

    if not all_dfs:
        raise FileNotFoundError(
            f"No NHANES data found in {data_dir}. "
            "Download XPT files from 07_DeepMix data directory first."
        )

    df = pd.concat(all_dfs, ignore_index=True)

    # Age filter
    df = df[df["RIDAGEYR"] >= min_age].copy()

    # Rename demo columns
    df = df.rename(columns={k: v for k, v in _DEMO_COLS.items() if k in df.columns})

    # LOD imputation for metals
    for col in _METAL_COLS:
        if col in df.columns:
            lod = _METAL_LOD.get(col, None)
            df[col] = lod_impute(df[col].values, lod=lod, method=lod_impute_method)

    # Log-transform exposures
    if log_transform_exposures:
        for col in _METAL_COLS:
            if col in df.columns:
                df[col] = log_transform(df[col].values)

    # Drop NA
    use_cols = _METAL_COLS + [outcome_col, "age", "sex", "race", "income_pir"]
    if drop_na:
        df = df.dropna(subset=[c for c in use_cols if c in df.columns])

    # Build arrays
    X = df[[c for c in _METAL_COLS if c in df.columns]].values.astype(float)
    Y = df[outcome_col].values.astype(float)

    cov_cols_present = [c for c in ["age", "sex", "race", "income_pir"] if c in df.columns]
    C = df[cov_cols_present].values.astype(float)
    W = df["survey_weight"].values.astype(float) if "survey_weight" in df.columns else np.ones(len(df))

    # Standardize
    if standardize:
        X = standardize_exposures(X)
        C = standardize_exposures(C)

    return {
        "X": X,
        "Y": Y,
        "C": C,
        "W": W,
        "names": _METAL_NAMES[: X.shape[1]],
        "cov_names": cov_cols_present,
        "outcome": outcome,
        "n": len(Y),
        "p": X.shape[1],
        "q": C.shape[1],
        "df": df,
    }
