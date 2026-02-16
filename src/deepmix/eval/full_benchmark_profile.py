from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..fit.gaussian import fit_gaussian_tabular
from ..report.interactive import write_interactive_report
from .mixture_benchmark import run_mixture_benchmark
from .nhanes_compare_batch import run_nhanes_core_compare_batch
from ..sim.scalability import run_scalability_simulation
from ..sim.type1_error import run_type1_error_simulation


def _core4_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    metrics = report.get("metrics", {})
    out: list[dict[str, Any]] = []
    for name in ("deepmix", "ols", "qgcomp", "wqs"):
        if name in metrics and isinstance(metrics[name], dict):
            rec = metrics[name]
            if "mse_test" in rec:
                out.append(
                    {
                        "model": str(name),
                        "mse_test": float(rec["mse_test"]),
                        "train_time_sec": float(rec.get("train_time_sec", 0.0)),
                    }
                )
    out = sorted(out, key=lambda r: float(r["mse_test"]))
    for i, r in enumerate(out):
        r["rank"] = int(i + 1)
    return out


def _load_niehs_cases(path: Path) -> list[dict[str, Any]]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(obj, dict) and "cases" in obj:
        cases = obj["cases"]
    else:
        cases = obj
    if not isinstance(cases, list):
        raise ValueError("niehs_cases_json must contain a list or {'cases': [...]} object")
    out: list[dict[str, Any]] = []
    for i, c in enumerate(cases):
        if not isinstance(c, dict):
            raise ValueError(f"niehs case at index {i} is not an object")
        req = ["data_path", "outcome", "exposures"]
        miss = [k for k in req if k not in c]
        if miss:
            raise ValueError(f"niehs case {i} missing required keys: {miss}")
        case = dict(c)
        case["name"] = str(case.get("name", f"case_{i:03d}"))
        case["data_path"] = str(case["data_path"])
        case["outcome"] = str(case["outcome"])
        case["exposures"] = [str(x) for x in case.get("exposures", [])]
        case["confounders"] = [str(x) for x in case.get("confounders", [])]
        case["entity_id_col"] = (None if case.get("entity_id_col") in (None, "") else str(case.get("entity_id_col")))
        out.append(case)
    return out


def run_full_benchmark_profile(
    *,
    out_dir: Path = Path("reports") / "full_benchmark_profile",
    seed: int = 0,
    deepmix_device: str = "auto",
    run_unified_sim: bool = True,
    run_type1: bool = True,
    run_scalability: bool = True,
    run_nhanes_core: bool = False,
    niehs_cases_json: Path | None = None,
    unified_replications: int = 20,
    unified_scenarios: list[str] | None = None,
    unified_n_values: list[int] | None = None,
    unified_p_values: list[int] | None = None,
    unified_rho_values: list[float] | None = None,
    unified_k: int = 3,
    unified_noise_sd: float = 1.0,
    unified_test_frac: float = 0.2,
    unified_deepmix_arch: str = "auto_dual",
    unified_deepmix_epochs: int = 120,
    unified_deepmix_hidden_dim: int = 64,
    unified_deepmix_patience: int = 20,
    unified_deepmix_min_delta: float = 0.0,
    unified_verbose: bool = False,
    include_bkmr: bool = True,
    bkmr_iter: int = 300,
    bkmr_train_max_n: int = 800,
    include_bart: bool = False,
    include_elastic_net: bool = True,
    include_super_learner: bool = True,
    type1_replications: int = 200,
    scalability_seeds: int = 5,
    qgcomp_backend: str = "official_r",
    qgcomp_rscript_bin: str = "Rscript",
    wqs_backend: str = "official_r",
    wqs_official_b: int = 100,
    wqs_official_validation: float = 0.4,
    wqs_official_rh: int = 1,
    wqs_rscript_bin: str = "Rscript",
    nhanes_run_dir: Path | None = None,
    nhanes_base_dir: Path = Path("reports") / "paper_eval" / "stage26_runs",
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "out_dir": str(out),
        "seed": int(seed),
        "deepmix_device": str(deepmix_device),
        "core_backends": {
            "qgcomp_backend": str(qgcomp_backend),
            "wqs_backend": str(wqs_backend),
            "qgcomp_rscript_bin": str(qgcomp_rscript_bin),
            "wqs_rscript_bin": str(wqs_rscript_bin),
            "unified_deepmix_arch": str(unified_deepmix_arch),
        },
        "sections": {},
        "paths": {},
    }

    if bool(run_unified_sim):
        scenarios_eff = ["LM", "LMI", "NM", "NMI"] if unified_scenarios is None else [str(x) for x in unified_scenarios]
        n_eff = [100, 250, 500, 1000] if unified_n_values is None else [int(x) for x in unified_n_values]
        p_eff = [5, 10, 15, 20] if unified_p_values is None else [int(x) for x in unified_p_values]
        rho_eff = [0.3, 0.75] if unified_rho_values is None else [float(x) for x in unified_rho_values]
        sim_out = out / "unified_simulation_benchmark.json"
        sim = run_mixture_benchmark(
            scenarios=scenarios_eff,
            n_values=n_eff,
            p_values=p_eff,
            rho_values=rho_eff,
            n_replications=int(unified_replications),
            k=int(unified_k),
            noise_sd=float(unified_noise_sd),
            test_frac=float(unified_test_frac),
            counteracting_effects=True,
            q_bins=4,
            qgcomp_backend=str(qgcomp_backend),
            qgcomp_rscript_bin=str(qgcomp_rscript_bin),
            wqs_backend=str(wqs_backend),
            wqs_official_b=int(wqs_official_b),
            wqs_official_validation=float(wqs_official_validation),
            wqs_official_rh=int(wqs_official_rh),
            wqs_rscript_bin=str(wqs_rscript_bin),
            deepmix_arch=str(unified_deepmix_arch),
            deepmix_epochs=int(unified_deepmix_epochs),
            deepmix_hidden_dim=int(unified_deepmix_hidden_dim),
            deepmix_lr=8e-4,
            deepmix_batch_size=256,
            deepmix_weight_decay=1e-6,
            deepmix_patience=int(unified_deepmix_patience),
            deepmix_min_delta=float(unified_deepmix_min_delta),
            deepmix_device=str(deepmix_device),
            include_elastic_net=bool(include_elastic_net),
            include_super_learner=bool(include_super_learner),
            super_learner_folds=5,
            super_learner_alpha=1.0,
            include_bkmr=bool(include_bkmr),
            bkmr_iter=int(bkmr_iter),
            bkmr_train_max_n=int(bkmr_train_max_n),
            include_bart=bool(include_bart),
            optional_baseline_fail_fast=False,
            out=sim_out,
            verbose=bool(unified_verbose),
        )
        summary["sections"]["unified_simulation"] = {
            "enabled": True,
            "scenarios": [str(x) for x in scenarios_eff],
            "n_values": [int(x) for x in n_eff],
            "p_values": [int(x) for x in p_eff],
            "rho_values": [float(x) for x in rho_eff],
            "deepmix_arch": str(unified_deepmix_arch),
            "deepmix_patience": int(unified_deepmix_patience),
            "deepmix_min_delta": float(unified_deepmix_min_delta),
            "runs": int(len(sim.get("per_run", []))),
            "aggregated_cells": int(len(sim.get("aggregated", []))),
            "runtime_sec": float(sim.get("total_runtime_sec", 0.0)),
            "optional_method_errors": sim.get("optional_method_errors", {}),
        }
        summary["paths"]["unified_simulation_json"] = str(sim_out)
    else:
        summary["sections"]["unified_simulation"] = {"enabled": False}

    if bool(run_type1):
        t1_out = out / "type1_error.json"
        t1 = run_type1_error_simulation(
            n=500,
            p=10,
            k=3,
            n_replications=int(type1_replications),
            epochs=60,
            out=t1_out,
            verbose=False,
        )
        summary["sections"]["type1_error"] = {
            "enabled": True,
            "n_replications": int(type1_replications),
            "false_positive_rates": t1.get("false_positive_rates", {}),
            "runtime_sec": float(t1.get("total_time_sec", 0.0)),
        }
        summary["paths"]["type1_error_json"] = str(t1_out)
    else:
        summary["sections"]["type1_error"] = {"enabled": False}

    if bool(run_scalability):
        sc_out = out / "scalability.json"
        sc = run_scalability_simulation(
            p_values=[20, 50, 100],
            n=2000,
            k=3,
            p_active=5,
            n_interactions=3,
            n_seeds=int(scalability_seeds),
            epochs=100,
            out=sc_out,
            verbose=False,
        )
        summary["sections"]["scalability"] = {
            "enabled": True,
            "n_runs": int(len(sc.get("per_run", []))),
            "n_aggregated": int(len(sc.get("aggregated", []))),
        }
        summary["paths"]["scalability_json"] = str(sc_out)
    else:
        summary["sections"]["scalability"] = {"enabled": False}

    if bool(run_nhanes_core):
        nh_out = out / "nhanes_core_compare_batch"
        nh = run_nhanes_core_compare_batch(
            run_dir=(None if nhanes_run_dir is None else Path(nhanes_run_dir)),
            base_dir=Path(nhanes_base_dir),
            out_dir=nh_out,
            dataset_side="external",
            missing_strategy="median_impute",
            seed=int(seed),
            epochs=260,
            device=str(deepmix_device),
            include_shap=False,
        )
        summary["sections"]["nhanes_core_batch"] = {
            "enabled": True,
            "n_cases_run": int(nh.get("n_cases_run", 0)),
            "n_cases_skipped": int(nh.get("n_cases_skipped", 0)),
            "deepmix_win_rate": float(nh.get("deepmix_win_rate", float("nan"))),
        }
        summary["paths"]["nhanes_core_batch_dir"] = str(nh_out)
    else:
        summary["sections"]["nhanes_core_batch"] = {"enabled": False}

    if niehs_cases_json is not None:
        cases = _load_niehs_cases(Path(niehs_cases_json))
        niehs_root = out / "niehs_cases"
        niehs_root.mkdir(parents=True, exist_ok=True)
        case_rows: list[dict[str, Any]] = []
        for i, case in enumerate(cases):
            case_name = str(case["name"])
            case_dir = niehs_root / case_name
            case_dir.mkdir(parents=True, exist_ok=True)
            report_json = case_dir / "compare_report.json"
            report_html = case_dir / "compare_report.html"
            report = fit_gaussian_tabular(
                data_path=Path(case["data_path"]),
                outcome=str(case["outcome"]),
                exposures=[str(x) for x in case["exposures"]],
                confounders=[str(x) for x in case.get("confounders", [])],
                interactions=True,
                standardize=True,
                dropna=True,
                test_frac=0.2,
                seed=int(seed) + int(i),
                epochs=260,
                lr=8e-4,
                batch_size=512,
                weight_decay=1e-6,
                hidden_dim=96,
                model_arch="emt",
                emt_quantile_bins=8,
                emt_use_vsn=True,
                emt_use_cnn_stem=True,
                emt_use_cross_attention=True,
                emt_drop_path_rate=0.05,
                emt_layer_scale_init=0.15,
                deepmix_ema_decay=0.997,
                deepmix_ensemble_members=3,
                deepmix_model_soup=True,
                stacking_enable=True,
                stacking_folds=5,
                stacking_meta_alpha=1.0,
                entity_id_col=(None if case.get("entity_id_col") is None else str(case["entity_id_col"])),
                strict_no_leakage=(case.get("entity_id_col") is not None),
                q=4,
                qgcomp_backend="official_r",
                wqs_backend="official_r",
                bkmr_baseline=bool(include_bkmr),
                missing_strategy="median_impute",
                device=str(deepmix_device),
                include_ml_baselines=False,
                include_shap=False,
                out_path=report_json,
            )
            write_interactive_report(report=report, out_path=report_html, title=f"NIEHS Case: {case_name}")
            core4 = _core4_rows(report)
            best = core4[0] if core4 else {"model": "n/a", "mse_test": float("nan")}
            deepmix_row = next((r for r in core4 if str(r.get("model")) == "deepmix"), None)
            case_rows.append(
                {
                    "name": case_name,
                    "data_path": str(case["data_path"]),
                    "best_model": str(best.get("model")),
                    "best_mse": float(best.get("mse_test", float("nan"))),
                    "deepmix_mse": (float(deepmix_row["mse_test"]) if deepmix_row is not None else float("nan")),
                    "deepmix_rank": (int(deepmix_row["rank"]) if deepmix_row is not None else -1),
                    "report_json": str(report_json),
                    "report_html": str(report_html),
                }
            )
        summary["sections"]["niehs_cases"] = {
            "enabled": True,
            "n_cases": int(len(case_rows)),
            "rows": case_rows,
        }
        summary["paths"]["niehs_cases_dir"] = str(niehs_root)
    else:
        summary["sections"]["niehs_cases"] = {"enabled": False}

    summary_path = out / "full_benchmark_profile_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["paths"]["summary_json"] = str(summary_path)
    return summary
