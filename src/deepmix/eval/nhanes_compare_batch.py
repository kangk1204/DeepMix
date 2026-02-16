from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..fit.gaussian import fit_gaussian_tabular
from ..report.interactive import write_interactive_report

CORE_SCENARIOS = ["recent_JI", "mid_HF", "historical_FE"]
CORE_PANELS = ["PBCD", "PFAS", "PHTHTE", "PAH", "OPD", "PERNT"]
CORE_OUTCOMES = ["ghb", "tchol"]
OUTCOME_VAR_MAP = {
    "ghb": "LBXGH",
    "tchol": "LBXTC",
    "glu": "LBXGLU",
    "hdl": "LBDHDD",
    "trigly": "LBXTR",
}


def _discover_latest_run_dir(base_dir: Path) -> Path:
    base = Path(base_dir)
    if not base.exists():
        raise FileNotFoundError(f"base_dir does not exist: {base}")
    cands = [d for d in base.iterdir() if d.is_dir() and (d / "panel_metadata.csv").exists()]
    if not cands:
        raise FileNotFoundError(f"No run directories with panel_metadata.csv under: {base}")
    cands = sorted(cands, key=lambda d: d.stat().st_mtime, reverse=True)
    return cands[0]


def _safe_float(x: Any, default: float = float("nan")) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float(default)


def _split_stems(stems: Any) -> list[str]:
    if stems is None:
        return []
    txt = str(stems).strip()
    if not txt:
        return []
    return [s for s in [x.strip() for x in txt.split(";")] if s]


def _load_columns(path: Path) -> list[str]:
    p = Path(path)
    sfx = p.suffix.lower()
    if sfx == ".csv":
        return list(pd.read_csv(p, nrows=0).columns)
    if sfx == ".parquet":
        return list(pd.read_parquet(p).columns)
    raise ValueError(f"Unsupported data format: {p}")


def _pick_suffix_col(columns: list[str], suffix: str, prefer_token: str | None = None) -> str:
    cands = [c for c in columns if str(c).endswith(str(suffix))]
    if len(cands) == 0:
        raise ValueError(f"Missing required column suffix: {suffix}")
    if len(cands) == 1:
        return str(cands[0])
    if prefer_token is not None:
        tok = str(prefer_token).upper()
        pref = [c for c in cands if tok in str(c).upper()]
        if len(pref) == 1:
            return str(pref[0])
    return str(sorted(cands)[0])


def _resolve_outcome_col(columns: list[str], *, outcome_file: str, outcome_key: str) -> str:
    out_key = str(outcome_key).strip().lower()
    var = OUTCOME_VAR_MAP.get(out_key)
    if var is not None:
        c = f"{outcome_file}__{var}"
        if c in columns:
            return c

    prefix = f"{outcome_file}__"
    cands = [c for c in columns if str(c).startswith(prefix)]
    if len(cands) == 1:
        return str(cands[0])

    if len(cands) > 1 and var is not None:
        hit = [c for c in cands if str(c).endswith(f"__{var}") or str(c).endswith(var)]
        if len(hit) == 1:
            return str(hit[0])
    raise ValueError(
        f"Cannot uniquely resolve outcome column for outcome_file={outcome_file!r}, outcome_key={outcome_key!r}"
    )


def _core4_comparison_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    metrics = report.get("metrics", {})
    if not isinstance(metrics, dict):
        raise RuntimeError("report.metrics is missing or malformed")

    required = ("deepmix", "ols", "qgcomp", "wqs")
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for model in required:
        rec = metrics.get(model)
        if not isinstance(rec, dict) or ("mse_test" not in rec):
            missing.append(model)
            continue
        try:
            mse = float(rec["mse_test"])
        except (TypeError, ValueError):
            missing.append(model)
            continue
        rows.append(
            {
                "model": str(model),
                "mse_test": mse,
                "train_time_sec": float(rec.get("train_time_sec", 0.0)),
            }
        )
    if missing:
        raise RuntimeError(
            "Core 4-way comparison requires all models: deepmix, ols, qgcomp, wqs. "
            f"Missing/invalid: {', '.join(missing)}"
        )

    rows = sorted(rows, key=lambda r: float(r["mse_test"]))
    best_mse = float(rows[0]["mse_test"])
    deepmix_mse = float(next(r["mse_test"] for r in rows if r["model"] == "deepmix"))
    for i, r in enumerate(rows):
        r["rank"] = int(i + 1)
        r["delta_vs_best"] = float(r["mse_test"] - best_mse)
        r["worse_than_best_pct"] = (
            100.0 * float(r["mse_test"] - best_mse) / best_mse if best_mse > 0.0 else float("nan")
        )
        r["delta_vs_deepmix"] = float(r["mse_test"] - deepmix_mse)
        r["worse_than_deepmix_pct"] = (
            100.0 * float(r["mse_test"] - deepmix_mse) / deepmix_mse if deepmix_mse > 0.0 else float("nan")
        )
    return rows


def _core4_markdown(rows: list[dict[str, Any]], *, title: str = "Core 4-Way Comparison") -> str:
    out = [
        f"# {title}",
        "",
        "| Rank | Model | Test MSE | Delta vs Best | Worse vs Best (%) | Train Time (s) |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        out.append(
            "| "
            + f"{int(r['rank'])} | {str(r['model'])} | "
            + f"{float(r['mse_test']):.6f} | {float(r['delta_vs_best']):.6f} | "
            + f"{float(r['worse_than_best_pct']):.2f} | {float(r['train_time_sec']):.3f} |"
        )
    out.append("")
    return "\n".join(out)


def _batch_summary_markdown(case_df: pd.DataFrame) -> str:
    out = [
        "# NHANES Core 4-Way Batch Summary",
        "",
        "| Scenario | Panel | Outcome | Best Model | Best MSE | DeepMix MSE | DeepMix Rank | Delta(best-deepmix) |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    if case_df is not None and not case_df.empty:
        srt = case_df.sort_values(["scenario", "panel", "outcome"]).reset_index(drop=True)
        for _, r in srt.iterrows():
            out.append(
                "| "
                + f"{r['scenario']} | {r['panel']} | {r['outcome']} | {r['best_model']} | "
                + f"{float(r['best_mse']):.6f} | {float(r['deepmix_mse']):.6f} | "
                + f"{int(r['deepmix_rank'])} | {float(r['deepmix_delta_vs_best']):.6f} |"
            )
    out.append("")
    return "\n".join(out)


def _prepare_case(
    *,
    row: pd.Series,
    dataset_side: str,
) -> dict[str, Any]:
    ds = str(dataset_side).strip().lower()
    if ds not in {"train", "external"}:
        raise ValueError("dataset_side must be one of: train, external")

    if ds == "train":
        data_path = Path(str(row["path_train"]))
        panel_file = str(row["panel_file_train"])
        outcome_file = str(row["outcome_file_train"])
    else:
        data_path = Path(str(row["path_external"]))
        panel_file = str(row["panel_file_test"])
        outcome_file = str(row["outcome_file_test"])

    if not data_path.exists():
        raise FileNotFoundError(f"Case data path does not exist: {data_path}")

    columns = _load_columns(data_path)
    stems = _split_stems(row.get("exposure_stems"))
    exposures = [f"{panel_file}__{s}" for s in stems if f"{panel_file}__{s}" in columns]
    if len(exposures) == 0:
        pref = f"{panel_file}__"
        exposures = [
            c
            for c in columns
            if str(c).startswith(pref) and (str(c).split("__", 1)[-1].startswith("LBX") or str(c).split("__", 1)[-1].startswith("URX"))
        ]
        exposures = sorted(exposures)
    if len(exposures) == 0:
        raise ValueError(f"No exposure columns resolved for panel_file={panel_file!r}")

    outcome_key = str(row["outcome"]).strip().lower()
    outcome_col = _resolve_outcome_col(columns, outcome_file=outcome_file, outcome_key=outcome_key)
    confounders = [
        _pick_suffix_col(columns, "__RIDAGEYR", prefer_token="DEMO"),
        _pick_suffix_col(columns, "__RIAGENDR", prefer_token="DEMO"),
        _pick_suffix_col(columns, "__BMXBMI", prefer_token="BMX"),
    ]
    return {
        "data_path": data_path,
        "outcome_col": outcome_col,
        "exposures": exposures,
        "confounders": confounders,
    }


def run_nhanes_core_compare_batch(
    *,
    run_dir: Path | None = None,
    base_dir: Path = Path("reports") / "paper_eval" / "stage26_runs",
    out_dir: Path = Path("reports") / "nhanes_core_compare_batch",
    dataset_side: str = "train",
    scenarios: list[str] | None = None,
    panels: list[str] | None = None,
    outcomes: list[str] | None = None,
    missing_strategy: str = "complete_case",
    seed: int = 0,
    epochs: int = 260,
    device: str = "auto",
    max_cases: int | None = None,
    include_shap: bool = False,
) -> dict[str, Any]:
    run_path = _discover_latest_run_dir(base_dir) if run_dir is None else Path(run_dir)
    meta_path = run_path / "panel_metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing file: {meta_path}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cases_root = out / "cases"
    cases_root.mkdir(parents=True, exist_ok=True)

    mdf = pd.read_csv(meta_path)
    if mdf.empty:
        raise ValueError(f"No rows in {meta_path}")

    req_cols = [
        "scenario",
        "panel",
        "outcome",
        "exposure_stems",
        "path_train",
        "path_external",
        "panel_file_train",
        "panel_file_test",
        "outcome_file_train",
        "outcome_file_test",
    ]
    miss = [c for c in req_cols if c not in mdf.columns]
    if miss:
        raise ValueError(f"Missing columns in panel metadata: {miss}")

    scenarios_eff = [str(x) for x in (CORE_SCENARIOS if scenarios is None else scenarios)]
    panels_eff = [str(x).upper() for x in (CORE_PANELS if panels is None else panels)]
    outcomes_eff = [str(x).lower() for x in (CORE_OUTCOMES if outcomes is None else outcomes)]
    mdf = mdf[
        mdf["scenario"].astype(str).isin(scenarios_eff)
        & mdf["panel"].astype(str).str.upper().isin(panels_eff)
        & mdf["outcome"].astype(str).str.lower().isin(outcomes_eff)
    ].copy()
    mdf = mdf.sort_values(["scenario", "panel", "outcome"]).reset_index(drop=True)
    if max_cases is not None and int(max_cases) > 0:
        mdf = mdf.head(int(max_cases)).copy()

    case_rows: list[dict[str, Any]] = []
    model_rows: list[dict[str, Any]] = []
    skipped_rows: list[dict[str, Any]] = []

    for i, row in mdf.iterrows():
        scenario = str(row["scenario"])
        panel = str(row["panel"]).upper()
        outcome = str(row["outcome"]).lower()
        case_id = f"{scenario}__{panel}__{outcome}"
        case_out = cases_root / case_id
        case_out.mkdir(parents=True, exist_ok=True)
        report_json = case_out / "compare_report.json"
        report_html = case_out / "compare_report.html"
        cmp_csv = case_out / "core4_comparison.csv"
        cmp_md = case_out / "core4_comparison.md"

        try:
            case_cfg = _prepare_case(row=row, dataset_side=dataset_side)
            report = fit_gaussian_tabular(
                data_path=case_cfg["data_path"],
                outcome=case_cfg["outcome_col"],
                exposures=[str(x) for x in case_cfg["exposures"]],
                confounders=[str(x) for x in case_cfg["confounders"]],
                interactions=True,
                standardize=True,
                dropna=True,
                test_frac=0.2,
                seed=int(seed) + int(i),
                epochs=int(epochs),
                lr=8e-4,
                batch_size=512,
                weight_decay=1e-6,
                hidden_dim=96,
                model_arch="emt",
                tf_n_heads=4,
                tf_n_layers=2,
                tf_ff_mult=2.0,
                tf_dropout=0.1,
                emt_quantile_bins=8,
                emt_use_vsn=True,
                emt_vsn_hidden=32,
                emt_attention_l1=0.001,
                emt_gate_l1=0.0005,
                emt_monotonicity=0.1,
                emt_monotonicity_delta=0.05,
                emt_use_cnn_stem=True,
                emt_cnn_kernel_size=3,
                emt_use_cross_attention=True,
                emt_pairwise_l1=0.0002,
                emt_pairwise_topk=min(24, max(8, int(len(case_cfg["exposures"]) * 2))),
                emt_pairwise_symmetric_forward=True,
                emt_pairwise_symmetry=0.0005,
                emt_token_dropout=0.05,
                emt_gate_entropy=0.0002,
                emt_component_balance=0.0005,
                emt_component_balance_target=0.6,
                q=4,
                wqs_direction="auto",
                device=str(device),
                deepmix_linear_head=True,
                val_frac=0.15,
                early_stopping_patience=30,
                early_stopping_min_delta=0.0,
                exposure_winsorize_tail=0.01,
                exposure_log1p=True,
                missing_strategy=str(missing_strategy),
                include_ml_baselines=False,
                include_shap=bool(include_shap),
                deepmix_shap_method="auto",
                shap_max_samples=220,
                shap_background_samples=90,
                shap_kernel_nsamples=180,
                importance_permutation=False,
                dose_response=True,
                dose_response_grid=41,
                interaction_surface=True,
                interaction_surface_grid=21,
                interaction_surface_topk=2,
                missing_robustness=False,
                noise_robustness=False,
                fairness_eval=False,
                pretrain_epochs=0,
                causal_dr=True,
                causal_delta=0.5,
                causal_ratio_clip=100.0,
                out_path=report_json,
            )
            write_interactive_report(
                report=report,
                out_path=report_html,
                title=f"NHANES Core Compare: {case_id}",
            )
            cmp_rows = _core4_comparison_rows(report)
            pd.DataFrame(cmp_rows).to_csv(cmp_csv, index=False)
            cmp_md.write_text(_core4_markdown(cmp_rows, title=f"Core 4-Way Comparison: {case_id}"), encoding="utf-8")

            best = dict(cmp_rows[0])
            dm = next(r for r in cmp_rows if str(r["model"]) == "deepmix")
            case_rows.append(
                {
                    "case_id": case_id,
                    "scenario": scenario,
                    "panel": panel,
                    "outcome": outcome,
                    "dataset_side": str(dataset_side),
                    "data_path": str(case_cfg["data_path"]),
                    "n_exposures": int(len(case_cfg["exposures"])),
                    "best_model": str(best["model"]),
                    "best_mse": float(best["mse_test"]),
                    "deepmix_mse": float(dm["mse_test"]),
                    "deepmix_rank": int(dm["rank"]),
                    "deepmix_delta_vs_best": float(dm["delta_vs_best"]),
                    "deepmix_is_best": bool(str(best["model"]) == "deepmix"),
                    "report_json": str(report_json),
                    "report_html": str(report_html),
                    "comparison_csv": str(cmp_csv),
                    "comparison_md": str(cmp_md),
                }
            )
            for r in cmp_rows:
                model_rows.append(
                    {
                        "case_id": case_id,
                        "scenario": scenario,
                        "panel": panel,
                        "outcome": outcome,
                        "dataset_side": str(dataset_side),
                        **r,
                    }
                )
        except Exception as e:
            skipped_rows.append(
                {
                    "case_id": case_id,
                    "scenario": scenario,
                    "panel": panel,
                    "outcome": outcome,
                    "dataset_side": str(dataset_side),
                    "reason": str(e),
                }
            )

    case_df = pd.DataFrame(case_rows)
    model_df = pd.DataFrame(model_rows)
    skipped_df = pd.DataFrame(skipped_rows)

    p_case = out / "batch_case_summary.csv"
    p_model = out / "batch_model_metrics.csv"
    p_skipped = out / "batch_skipped.csv"
    p_md = out / "batch_case_summary.md"
    p_json = out / "batch_summary.json"

    case_df.to_csv(p_case, index=False)
    model_df.to_csv(p_model, index=False)
    skipped_df.to_csv(p_skipped, index=False)
    p_md.write_text(_batch_summary_markdown(case_df), encoding="utf-8")

    deepmix_win_rate = float(case_df["deepmix_is_best"].mean()) if not case_df.empty else float("nan")
    best_counts = (
        {str(k): int(v) for k, v in case_df["best_model"].value_counts().to_dict().items()}
        if not case_df.empty
        else {}
    )
    summary = {
        "run_dir": str(run_path),
        "panel_metadata_path": str(meta_path),
        "dataset_side": str(dataset_side),
        "requested": {
            "scenarios": scenarios_eff,
            "panels": panels_eff,
            "outcomes": outcomes_eff,
            "max_cases": (None if max_cases is None else int(max_cases)),
        },
        "n_cases_requested": int(mdf.shape[0]),
        "n_cases_run": int(case_df.shape[0]),
        "n_cases_skipped": int(skipped_df.shape[0]),
        "deepmix_win_rate": deepmix_win_rate,
        "best_model_counts": best_counts,
        "paths": {
            "batch_case_summary_csv": str(p_case),
            "batch_model_metrics_csv": str(p_model),
            "batch_skipped_csv": str(p_skipped),
            "batch_case_summary_md": str(p_md),
        },
    }
    p_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    summary["paths"]["batch_summary_json"] = str(p_json)
    return summary

