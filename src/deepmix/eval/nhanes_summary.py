from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _discover_latest_run_dir(base_dir: Path) -> Path:
    base = Path(base_dir)
    if not base.exists():
        raise FileNotFoundError(f"base_dir does not exist: {base}")
    cands = [d for d in base.iterdir() if d.is_dir() and (d / "external_seed_metrics.csv").exists()]
    if not cands:
        raise FileNotFoundError(f"No stage26 run directories with external_seed_metrics.csv under: {base}")
    cands = sorted(cands, key=lambda d: d.stat().st_mtime, reverse=True)
    return cands[0]


def _discover_run_dirs(base_dir: Path) -> list[Path]:
    base = Path(base_dir)
    if not base.exists():
        raise FileNotFoundError(f"base_dir does not exist: {base}")
    cands = [d for d in base.iterdir() if d.is_dir() and (d / "external_seed_metrics.csv").exists()]
    if not cands:
        raise FileNotFoundError(f"No stage26 run directories with external_seed_metrics.csv under: {base}")
    return sorted(cands, key=lambda d: d.stat().st_mtime, reverse=True)


def _safe_float(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def summarize_stage26_run(
    *,
    run_dir: Path | None = None,
    base_dir: Path = Path("reports") / "paper_eval" / "stage26_runs",
) -> dict[str, Any]:
    run_path = _discover_latest_run_dir(base_dir) if run_dir is None else Path(run_dir)
    metrics_path = run_path / "external_seed_metrics.csv"
    panel_meta_path = run_path / "panel_metadata.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing file: {metrics_path}")
    if not panel_meta_path.exists():
        raise FileNotFoundError(f"Missing file: {panel_meta_path}")

    mdf = pd.read_csv(metrics_path)
    pdf = pd.read_csv(panel_meta_path)
    if mdf.empty:
        raise ValueError(f"No rows in {metrics_path}")

    req_m = ["scenario", "panel", "outcome", "seed", "model", "mse_external", "n_train", "n_test", "p_exposures"]
    missing_m = [c for c in req_m if c not in mdf.columns]
    if missing_m:
        raise ValueError(f"Missing columns in metrics file: {missing_m}")

    req_p = ["scenario", "panel", "outcome", "n_exposures", "complete_n_train", "complete_n_test"]
    missing_p = [c for c in req_p if c not in pdf.columns]
    if missing_p:
        raise ValueError(f"Missing columns in panel metadata file: {missing_p}")

    mdf = mdf.copy()
    mdf["mse_external"] = pd.to_numeric(mdf["mse_external"], errors="coerce")
    mdf = mdf[np.isfinite(mdf["mse_external"])].copy()
    if mdf.empty:
        raise ValueError("All mse_external values are non-finite")

    group_cols = ["scenario", "panel", "outcome", "seed"]
    win_rows: list[dict[str, Any]] = []
    for key, g in mdf.groupby(group_cols, dropna=False):
        dm = g[g["model"] == "deepmix"]
        base = g[g["model"] != "deepmix"]
        if dm.empty or base.empty:
            continue
        dm_mse = float(dm["mse_external"].iloc[0])
        best_idx = int(np.argmin(base["mse_external"].to_numpy(dtype=float)))
        best_row = base.iloc[best_idx]
        best_mse = float(best_row["mse_external"])
        best_model = str(best_row["model"])
        improved = bool(dm_mse < best_mse)
        equal = bool(np.isclose(dm_mse, best_mse, rtol=0.0, atol=1e-12))
        win_rows.append(
            {
                "scenario": str(key[0]),
                "panel": str(key[1]),
                "outcome": str(key[2]),
                "seed": int(key[3]),
                "deepmix_mse": dm_mse,
                "best_baseline_mse": best_mse,
                "best_baseline_model": best_model,
                "delta_mse": float(best_mse - dm_mse),
                "improvement_pct": (100.0 * (best_mse - dm_mse) / best_mse) if best_mse > 0 else float("nan"),
                "deepmix_win": improved,
                "deepmix_tie": equal,
            }
        )
    wins_df = pd.DataFrame(win_rows)

    model_perf = (
        mdf.groupby("model", dropna=False)["mse_external"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
        .sort_values("mean", ascending=True)
    )

    panel_outcome = (
        wins_df.groupby(["panel", "outcome"], dropna=False)[["deepmix_win", "delta_mse", "improvement_pct"]]
        .agg(
            n=("deepmix_win", "size"),
            deepmix_win_rate=("deepmix_win", "mean"),
            delta_mse_mean=("delta_mse", "mean"),
            improvement_pct_mean=("improvement_pct", "mean"),
        )
        .reset_index()
        .sort_values(["outcome", "panel"])
        if not wins_df.empty
        else pd.DataFrame(
            columns=["panel", "outcome", "n", "deepmix_win_rate", "delta_mse_mean", "improvement_pct_mean"]
        )
    )

    coverage = (
        pdf.groupby(["scenario", "panel", "outcome"], dropna=False)
        .agg(
            n_exposures=("n_exposures", "max"),
            complete_n_train_min=("complete_n_train", "min"),
            complete_n_train_max=("complete_n_train", "max"),
            complete_n_test_min=("complete_n_test", "min"),
            complete_n_test_max=("complete_n_test", "max"),
        )
        .reset_index()
        .sort_values(["scenario", "outcome", "panel"])
    )

    deepmix_win_rate = (
        float(np.mean(wins_df["deepmix_win"].to_numpy(dtype=float))) if not wins_df.empty else float("nan")
    )
    deepmix_tie_rate = (
        float(np.mean(wins_df["deepmix_tie"].to_numpy(dtype=float))) if not wins_df.empty else float("nan")
    )

    return {
        "run_dir": str(run_path),
        "metrics_path": str(metrics_path),
        "panel_metadata_path": str(panel_meta_path),
        "n_case_rows": int(mdf.shape[0]),
        "n_models": int(mdf["model"].nunique()),
        "n_scenarios": int(mdf["scenario"].nunique()),
        "n_panels": int(mdf["panel"].nunique()),
        "n_outcomes": int(mdf["outcome"].nunique()),
        "n_seeds": int(mdf["seed"].nunique()),
        "deepmix_win_rate_vs_best_baseline": deepmix_win_rate,
        "deepmix_tie_rate_vs_best_baseline": deepmix_tie_rate,
        "model_performance": model_perf.to_dict(orient="records"),
        "deepmix_casewise_vs_best_baseline": wins_df.to_dict(orient="records"),
        "panel_outcome_summary": panel_outcome.to_dict(orient="records"),
        "coverage_summary": coverage.to_dict(orient="records"),
    }


def _infer_missing_strategy(run_path: Path, metrics_df: pd.DataFrame) -> str:
    if "missing_strategy" in metrics_df.columns:
        vals = [str(x).strip() for x in metrics_df["missing_strategy"].dropna().unique() if str(x).strip()]
        vals = sorted(set(vals))
        if len(vals) == 1:
            return vals[0]
        if len(vals) > 1:
            return f"mixed[{','.join(vals)}]"

    summary_path = Path(run_path) / "stage26_summary.json"
    if summary_path.exists():
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            v = str(payload.get("missing_strategy", "")).strip()
            if v:
                return v
        except Exception:
            pass
    return "unknown"


def _run_sample_gain_summary(run_path: Path) -> dict[str, float]:
    panel_meta_path = Path(run_path) / "panel_metadata.csv"
    if not panel_meta_path.exists():
        return {
            "train_sample_gain_pct_mean": float("nan"),
            "test_sample_gain_pct_mean": float("nan"),
            "train_sample_gain_pct_median": float("nan"),
            "test_sample_gain_pct_median": float("nan"),
        }

    try:
        pdf = pd.read_csv(panel_meta_path)
    except Exception:
        return {
            "train_sample_gain_pct_mean": float("nan"),
            "test_sample_gain_pct_mean": float("nan"),
            "train_sample_gain_pct_median": float("nan"),
            "test_sample_gain_pct_median": float("nan"),
        }

    required = {"complete_n_train", "complete_n_test", "effective_n_train", "effective_n_test"}
    if not required.issubset(set(pdf.columns)):
        return {
            "train_sample_gain_pct_mean": float("nan"),
            "test_sample_gain_pct_mean": float("nan"),
            "train_sample_gain_pct_median": float("nan"),
            "test_sample_gain_pct_median": float("nan"),
        }

    c_tr = pd.to_numeric(pdf["complete_n_train"], errors="coerce").to_numpy(dtype=float)
    c_te = pd.to_numeric(pdf["complete_n_test"], errors="coerce").to_numpy(dtype=float)
    e_tr = pd.to_numeric(pdf["effective_n_train"], errors="coerce").to_numpy(dtype=float)
    e_te = pd.to_numeric(pdf["effective_n_test"], errors="coerce").to_numpy(dtype=float)
    g_tr = np.where(np.isfinite(c_tr) & np.isfinite(e_tr) & (c_tr > 0.0), 100.0 * (e_tr - c_tr) / c_tr, np.nan)
    g_te = np.where(np.isfinite(c_te) & np.isfinite(e_te) & (c_te > 0.0), 100.0 * (e_te - c_te) / c_te, np.nan)
    return {
        "train_sample_gain_pct_mean": float(np.nanmean(g_tr)) if np.any(np.isfinite(g_tr)) else float("nan"),
        "test_sample_gain_pct_mean": float(np.nanmean(g_te)) if np.any(np.isfinite(g_te)) else float("nan"),
        "train_sample_gain_pct_median": float(np.nanmedian(g_tr)) if np.any(np.isfinite(g_tr)) else float("nan"),
        "test_sample_gain_pct_median": float(np.nanmedian(g_te)) if np.any(np.isfinite(g_te)) else float("nan"),
    }


def _deepmix_rank_summary(mdf: pd.DataFrame) -> dict[str, float]:
    group_cols = ["scenario", "panel", "outcome", "seed"]
    ranks: list[int] = []
    for _key, g in mdf.groupby(group_cols, dropna=False):
        g2 = g.sort_values("mse_external", ascending=True).reset_index(drop=True)
        idx = np.where(g2["model"].astype(str).to_numpy() == "deepmix")[0]
        if idx.size == 0:
            continue
        ranks.append(int(idx[0]) + 1)
    if len(ranks) == 0:
        return {
            "deepmix_rank_mean": float("nan"),
            "deepmix_rank_median": float("nan"),
            "deepmix_top1_rate": float("nan"),
            "deepmix_top3_rate": float("nan"),
        }
    rr = np.asarray(ranks, dtype=float)
    return {
        "deepmix_rank_mean": float(np.mean(rr)),
        "deepmix_rank_median": float(np.median(rr)),
        "deepmix_top1_rate": float(np.mean(rr <= 1.0)),
        "deepmix_top3_rate": float(np.mean(rr <= 3.0)),
    }


def summarize_stage26_missing_sweep(
    *,
    run_dirs: list[Path] | None = None,
    base_dir: Path = Path("reports") / "paper_eval" / "stage26_runs",
) -> dict[str, Any]:
    runs = [Path(r) for r in run_dirs] if run_dirs is not None and len(run_dirs) > 0 else _discover_run_dirs(base_dir)

    run_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    model_frames: list[pd.DataFrame] = []

    for run in runs:
        metrics_path = run / "external_seed_metrics.csv"
        if not metrics_path.exists():
            continue
        mdf = pd.read_csv(metrics_path)
        if mdf.empty:
            continue
        if "mse_external" not in mdf.columns:
            continue
        mdf = mdf.copy()
        mdf["mse_external"] = pd.to_numeric(mdf["mse_external"], errors="coerce")
        mdf = mdf[np.isfinite(mdf["mse_external"])].copy()
        if mdf.empty:
            continue

        strategy = _infer_missing_strategy(run_path=run, metrics_df=mdf)
        mdf["missing_strategy"] = str(strategy)
        mdf["run_dir"] = str(run)
        model_frames.append(mdf[["run_dir", "missing_strategy", "model", "mse_external"]].copy())

        run_summary = summarize_stage26_run(run_dir=run, base_dir=base_dir)
        gain_summary = _run_sample_gain_summary(run)
        rank_summary = _deepmix_rank_summary(mdf)
        deepmix_mean = float(np.mean(mdf.loc[mdf["model"] == "deepmix", "mse_external"])) if np.any(
            mdf["model"].to_numpy() == "deepmix"
        ) else float("nan")
        baseline_means = (
            mdf.loc[mdf["model"] != "deepmix"]
            .groupby("model", dropna=False)["mse_external"]
            .mean()
            .sort_values(ascending=True)
        )
        best_baseline_mean = float(baseline_means.iloc[0]) if baseline_means.shape[0] > 0 else float("nan")
        run_rows.append(
            {
                "run_dir": str(run),
                "missing_strategy": str(strategy),
                "n_case_rows": int(run_summary.get("n_case_rows", 0)),
                "n_models": int(run_summary.get("n_models", 0)),
                "n_panels": int(run_summary.get("n_panels", 0)),
                "n_outcomes": int(run_summary.get("n_outcomes", 0)),
                "deepmix_win_rate_vs_best_baseline": _safe_float(
                    run_summary.get("deepmix_win_rate_vs_best_baseline", float("nan"))
                ),
                "deepmix_tie_rate_vs_best_baseline": _safe_float(
                    run_summary.get("deepmix_tie_rate_vs_best_baseline", float("nan"))
                ),
                "deepmix_mean_mse": deepmix_mean,
                "best_baseline_mean_mse": best_baseline_mean,
                "delta_mean_mse_vs_best_baseline": (
                    best_baseline_mean - deepmix_mean
                    if np.isfinite(best_baseline_mean) and np.isfinite(deepmix_mean)
                    else float("nan")
                ),
                **gain_summary,
                **rank_summary,
            }
        )
        for row in run_summary.get("deepmix_casewise_vs_best_baseline", []):
            case_rows.append(
                {
                    "run_dir": str(run),
                    "missing_strategy": str(strategy),
                    **row,
                }
            )

    run_df = pd.DataFrame(run_rows)
    case_df = pd.DataFrame(case_rows)
    model_df = pd.concat(model_frames, axis=0, ignore_index=True) if model_frames else pd.DataFrame()

    strategy_case = (
        case_df.groupby("missing_strategy", dropna=False)
        .agg(
            n_cases=("deepmix_win", "size"),
            deepmix_win_rate=("deepmix_win", "mean"),
            deepmix_tie_rate=("deepmix_tie", "mean"),
            delta_mse_mean=("delta_mse", "mean"),
            improvement_pct_mean=("improvement_pct", "mean"),
        )
        .reset_index()
        .sort_values(["deepmix_win_rate", "delta_mse_mean"], ascending=[False, False])
        if not case_df.empty
        else pd.DataFrame(
            columns=[
                "missing_strategy",
                "n_cases",
                "deepmix_win_rate",
                "deepmix_tie_rate",
                "delta_mse_mean",
                "improvement_pct_mean",
            ]
        )
    )

    strategy_model = (
        model_df.groupby(["missing_strategy", "model"], dropna=False)["mse_external"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
        .sort_values(["missing_strategy", "mean"], ascending=[True, True])
        if not model_df.empty
        else pd.DataFrame(columns=["missing_strategy", "model", "count", "mean", "median", "std", "min", "max"])
    )

    strategy_run = (
        run_df.groupby("missing_strategy", dropna=False)
        .agg(
            n_runs=("run_dir", "size"),
            deepmix_win_rate_run_mean=("deepmix_win_rate_vs_best_baseline", "mean"),
            deepmix_tie_rate_run_mean=("deepmix_tie_rate_vs_best_baseline", "mean"),
            deepmix_mean_mse_run_mean=("deepmix_mean_mse", "mean"),
            best_baseline_mean_mse_run_mean=("best_baseline_mean_mse", "mean"),
            delta_mean_mse_run_mean=("delta_mean_mse_vs_best_baseline", "mean"),
            train_sample_gain_pct_mean=("train_sample_gain_pct_mean", "mean"),
            test_sample_gain_pct_mean=("test_sample_gain_pct_mean", "mean"),
            deepmix_rank_mean=("deepmix_rank_mean", "mean"),
            deepmix_top1_rate_mean=("deepmix_top1_rate", "mean"),
            deepmix_top3_rate_mean=("deepmix_top3_rate", "mean"),
        )
        .reset_index()
        .sort_values(
            ["deepmix_win_rate_run_mean", "delta_mean_mse_run_mean", "deepmix_rank_mean"],
            ascending=[False, False, True],
        )
        if not run_df.empty
        else pd.DataFrame(
            columns=[
                "missing_strategy",
                "n_runs",
                "deepmix_win_rate_run_mean",
                "deepmix_tie_rate_run_mean",
                "deepmix_mean_mse_run_mean",
                "best_baseline_mean_mse_run_mean",
                "delta_mean_mse_run_mean",
                "train_sample_gain_pct_mean",
                "test_sample_gain_pct_mean",
                "deepmix_rank_mean",
                "deepmix_top1_rate_mean",
                "deepmix_top3_rate_mean",
            ]
        )
    )

    top_gain_cases = (
        case_df.sort_values("delta_mse", ascending=False).head(50).to_dict(orient="records")
        if not case_df.empty
        else []
    )
    top_loss_cases = (
        case_df.sort_values("delta_mse", ascending=True).head(50).to_dict(orient="records")
        if not case_df.empty
        else []
    )

    return {
        "base_dir": str(base_dir),
        "n_runs": int(run_df.shape[0]),
        "runs": run_df.sort_values(["missing_strategy", "run_dir"]).to_dict(orient="records")
        if not run_df.empty
        else [],
        "strategy_case_summary": strategy_case.to_dict(orient="records"),
        "strategy_run_summary": strategy_run.to_dict(orient="records"),
        "strategy_model_performance": strategy_model.to_dict(orient="records"),
        "casewise_rows": case_df.to_dict(orient="records") if not case_df.empty else [],
        "top_gain_cases": top_gain_cases,
        "top_loss_cases": top_loss_cases,
    }


def write_stage26_summary_outputs(*, summary: dict[str, Any], out_dir: Path) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    p_json = out / "nhanes_generalization_summary.json"
    p_model = out / "model_performance.csv"
    p_case = out / "deepmix_casewise_vs_best_baseline.csv"
    p_panel = out / "panel_outcome_summary.csv"
    p_cov = out / "coverage_summary.csv"

    p_json.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    pd.DataFrame(summary.get("model_performance", [])).to_csv(p_model, index=False)
    pd.DataFrame(summary.get("deepmix_casewise_vs_best_baseline", [])).to_csv(p_case, index=False)
    pd.DataFrame(summary.get("panel_outcome_summary", [])).to_csv(p_panel, index=False)
    pd.DataFrame(summary.get("coverage_summary", [])).to_csv(p_cov, index=False)

    return {
        "summary_json": str(p_json),
        "model_performance_csv": str(p_model),
        "casewise_csv": str(p_case),
        "panel_outcome_csv": str(p_panel),
        "coverage_csv": str(p_cov),
    }


def write_stage26_missing_sweep_outputs(*, summary: dict[str, Any], out_dir: Path) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    p_json = out / "nhanes_missing_sweep_summary.json"
    p_runs = out / "run_overview.csv"
    p_case = out / "strategy_case_summary.csv"
    p_run = out / "strategy_run_summary.csv"
    p_model = out / "strategy_model_performance.csv"
    p_casewise = out / "casewise_rows.csv"
    p_top_gain = out / "top_gain_cases.csv"
    p_top_loss = out / "top_loss_cases.csv"

    p_json.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    pd.DataFrame(summary.get("runs", [])).to_csv(p_runs, index=False)
    pd.DataFrame(summary.get("strategy_case_summary", [])).to_csv(p_case, index=False)
    pd.DataFrame(summary.get("strategy_run_summary", [])).to_csv(p_run, index=False)
    pd.DataFrame(summary.get("strategy_model_performance", [])).to_csv(p_model, index=False)
    pd.DataFrame(summary.get("casewise_rows", [])).to_csv(p_casewise, index=False)
    pd.DataFrame(summary.get("top_gain_cases", [])).to_csv(p_top_gain, index=False)
    pd.DataFrame(summary.get("top_loss_cases", [])).to_csv(p_top_loss, index=False)

    return {
        "summary_json": str(p_json),
        "run_overview_csv": str(p_runs),
        "strategy_case_csv": str(p_case),
        "strategy_run_csv": str(p_run),
        "strategy_model_csv": str(p_model),
        "casewise_rows_csv": str(p_casewise),
        "top_gain_cases_csv": str(p_top_gain),
        "top_loss_cases_csv": str(p_top_loss),
    }
