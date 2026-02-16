from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

try:
    import pandas as pd
except ModuleNotFoundError as e:  # pragma: no cover
    raise ModuleNotFoundError(
        "deepmix.data.nhanes_tabular requires pandas. Install with `pip install pandas` "
        "or `pip install -e '.[data]'` in a venv."
    ) from e

from .nhanes import NhanesDownloadSpec


def _ensure_seqn_int(df: "pd.DataFrame") -> "pd.DataFrame":
    if "SEQN" in df.columns:
        # SAS numeric -> float; prefer nullable integer.
        df = df.copy()
        df["SEQN"] = pd.to_numeric(df["SEQN"], errors="coerce").astype("Int64")
    return df


def load_nhanes_xpt(
    *,
    cycle: str,
    file: str,
    data_dir: str | None = None,
    force_download: bool = False,
) -> "pd.DataFrame":
    """
    Download (if needed) and load an NHANES XPT file into a pandas DataFrame.
    """
    spec = NhanesDownloadSpec(cycle=cycle, file=file)
    path = spec.download(data_dir=data_dir, force=force_download)
    df = pd.read_sas(path, format="xport")
    df.columns = [str(c).strip() for c in df.columns]
    return _ensure_seqn_int(df)


def nhanes_columns(
    *,
    cycle: str,
    file: str,
    data_dir: str | None = None,
    force_download: bool = False,
) -> list[str]:
    df = load_nhanes_xpt(cycle=cycle, file=file, data_dir=data_dir, force_download=force_download)
    return [str(c) for c in df.columns]


def _prefix_non_key_columns(df: "pd.DataFrame", prefix: str, key: str = "SEQN") -> "pd.DataFrame":
    ren = {c: f"{prefix}__{c}" for c in df.columns if c != key}
    return df.rename(columns=ren)


def _validate_unique_key(df: "pd.DataFrame", *, key: str, table: str) -> None:
    if key not in df.columns:
        raise ValueError(f"{table}: missing merge key column {key!r}")
    if df[key].isna().any():
        raise ValueError(f"{table}: key column {key!r} contains NA values")
    if df[key].duplicated().any():
        # Many NHANES tables are 1 row per participant, but some aren't.
        raise ValueError(
            f"{table}: key column {key!r} has duplicate values (not 1 row per participant). "
            "If this is expected, you need an aggregation step before merging."
        )


def merge_nhanes_tables(
    *,
    cycle: str,
    files: list[str],
    data_dir: str | None = None,
    how: Literal["left", "inner", "outer"] = "left",
    prefix_columns: bool = False,
    force_download: bool = False,
    key: str = "SEQN",
) -> "pd.DataFrame":
    """
    Load and merge multiple NHANES XPT tables on SEQN.

    By default it keeps the first table's row set (left join).
    """
    if not files:
        raise ValueError("files must be a non-empty list")

    dfs: list[tuple[str, "pd.DataFrame"]] = []
    for f in files:
        df = load_nhanes_xpt(cycle=cycle, file=f, data_dir=data_dir, force_download=force_download)
        _validate_unique_key(df, key=key, table=f)
        if prefix_columns:
            df = _prefix_non_key_columns(df, prefix=f, key=key)
        dfs.append((f, df))

    base_file, out = dfs[0]
    for f, df in dfs[1:]:
        # Detect collisions early to avoid pandas' default _x/_y suffixes.
        overlap = set(out.columns).intersection(set(df.columns)) - {key}
        if overlap:
            cols = ", ".join(sorted(overlap)[:10])
            raise ValueError(
                f"Column name collision when merging {base_file!r} with {f!r}: {cols}. "
                "Re-run with --prefix to namespace columns by file code."
            )
        out = out.merge(df, on=key, how=how)
    return out


def write_table(df: "pd.DataFrame", out_path: Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suf = out_path.suffix.lower()
    if suf == ".csv":
        df.to_csv(out_path, index=False)
        return
    if suf in (".parquet", ".pq"):
        df.to_parquet(out_path, index=False)
        return
    raise ValueError(f"Unsupported output format: {out_path} (use .csv or .parquet)")

