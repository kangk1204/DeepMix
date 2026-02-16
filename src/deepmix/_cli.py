from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import json

from .data.nhanes import (
    NhanesDownloadSpec,
    download_nhanes_manifest,
    list_nhanes_component_files,
    nhanes_xpt_url,
)


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(str(name)) is not None


_OFFICIAL_R_BASELINE_PACKAGES = ("qgcomp", "gWQS", "bkmr")


def _resolve_r_libs_user(path_like: str | None) -> str | None:
    if path_like is None:
        return None
    s = str(path_like).strip()
    if not s:
        return None
    return str(Path(s).expanduser())


def _pick_r_libs_user(cli_value: str | None) -> str | None:
    explicit = _resolve_r_libs_user(cli_value)
    if explicit is not None:
        return explicit
    from_env = _resolve_r_libs_user(os.environ.get("R_LIBS_USER"))
    if from_env is not None:
        return from_env
    local_default = Path.home() / ".deepmix_r_lib"
    if local_default.exists():
        return str(local_default)
    return None


def _r_package_status(
    *,
    rscript_bin: str,
    packages: tuple[str, ...],
    r_libs_user: str | None,
) -> dict[str, object]:
    script = r"""
args <- commandArgs(trailingOnly=TRUE)
out_pkg <- args[[1]]
out_lib <- args[[2]]
pkg_csv <- args[[3]]
pkgs <- strsplit(pkg_csv, ",", fixed=TRUE)[[1]]
rows <- data.frame(package=character(), installed=logical(), version=character(), stringsAsFactors=FALSE)
for (p in pkgs) {
  ok <- requireNamespace(p, quietly=TRUE)
  ver <- if (ok) as.character(utils::packageVersion(p)) else ""
  rows <- rbind(rows, data.frame(package=p, installed=ok, version=ver, stringsAsFactors=FALSE))
}
write.csv(rows, out_pkg, row.names=FALSE)
writeLines(.libPaths(), out_lib)
"""
    with tempfile.TemporaryDirectory(prefix="deepmix_r_doctor_") as td:
        td_path = Path(td)
        script_path = td_path / "check_packages.R"
        pkg_path = td_path / "packages.csv"
        lib_path = td_path / "libpaths.txt"
        script_path.write_text(script, encoding="utf-8")

        env = os.environ.copy()
        if r_libs_user:
            env["R_LIBS_USER"] = str(r_libs_user)

        proc = subprocess.run(
            [
                str(rscript_bin),
                str(script_path),
                str(pkg_path),
                str(lib_path),
                ",".join(packages),
            ],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            return {
                "checked": True,
                "ok": False,
                "error": detail,
                "r_libs_user": ("" if r_libs_user is None else str(r_libs_user)),
                "packages": [],
                "libpaths": [],
            }

        records: list[dict[str, object]] = []
        with pkg_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                name = str(row.get("package", "")).strip()
                installed_str = str(row.get("installed", "")).strip().lower()
                installed = installed_str in {"true", "t", "1"}
                version = str(row.get("version", "")).strip()
                records.append(
                    {
                        "package": name,
                        "installed": bool(installed),
                        "version": version,
                    }
                )

        libpaths = [ln.strip() for ln in lib_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        all_ok = all(bool(r.get("installed", False)) for r in records) if records else False
        return {
            "checked": True,
            "ok": bool(all_ok),
            "error": "",
            "r_libs_user": ("" if r_libs_user is None else str(r_libs_user)),
            "packages": records,
            "libpaths": libpaths,
        }


def _install_r_baselines(
    *,
    rscript_bin: str,
    packages: tuple[str, ...],
    cran_mirror: str,
    r_libs_user: str | None,
) -> dict[str, object]:
    script = r"""
args <- commandArgs(trailingOnly=TRUE)
lib_target <- args[[1]]
cran <- args[[2]]
pkg_csv <- args[[3]]
out_path <- args[[4]]
pkgs <- strsplit(pkg_csv, ",", fixed=TRUE)[[1]]
if (nzchar(lib_target)) {
  dir.create(lib_target, recursive=TRUE, showWarnings=FALSE)
  lib_target_norm <- normalizePath(lib_target, winslash="/", mustWork=FALSE)
  .libPaths(unique(c(lib_target_norm, .libPaths())))
}
missing_before <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly=TRUE)]
if (length(missing_before) > 0) {
  utils::install.packages(missing_before, repos=cran)
}
missing_after <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly=TRUE)]
installed_after <- pkgs[vapply(pkgs, requireNamespace, logical(1), quietly=TRUE)]
write.csv(data.frame(package=installed_after, stringsAsFactors=FALSE), out_path, row.names=FALSE)
if (length(missing_after) > 0) {
  stop(paste("Still missing after install:", paste(missing_after, collapse=", ")))
}
"""
    if r_libs_user is None:
        r_libs_user = str(Path.home() / ".deepmix_r_lib")

    with tempfile.TemporaryDirectory(prefix="deepmix_r_install_") as td:
        td_path = Path(td)
        script_path = td_path / "install_packages.R"
        out_path = td_path / "installed.csv"
        script_path.write_text(script, encoding="utf-8")

        env = os.environ.copy()
        env["R_LIBS_USER"] = str(r_libs_user)

        try:
            proc = subprocess.run(
                [
                    str(rscript_bin),
                    str(script_path),
                    str(r_libs_user),
                    str(cran_mirror),
                    ",".join(packages),
                    str(out_path),
                ],
                capture_output=True,
                text=True,
                check=False,
                env=env,
            )
        except Exception as e:  # pragma: no cover
            return {
                "attempted": True,
                "ok": False,
                "r_libs_user": str(r_libs_user),
                "cran_mirror": str(cran_mirror),
                "requested_packages": list(packages),
                "installed_packages": [],
                "detail": str(e),
            }

        installed_pkgs: list[str] = []
        if out_path.exists():
            with out_path.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    nm = str(row.get("package", "")).strip()
                    if nm:
                        installed_pkgs.append(nm)

        detail = (proc.stderr or proc.stdout or "").strip()
        return {
            "attempted": True,
            "ok": proc.returncode == 0,
            "r_libs_user": str(r_libs_user),
            "cran_mirror": str(cran_mirror),
            "requested_packages": list(packages),
            "installed_packages": installed_pkgs,
            "detail": detail,
        }


def _doctor_report(
    *,
    rscript_bin: str = "Rscript",
    r_libs_user: str | None = None,
    check_r_baselines: bool = True,
    packages: tuple[str, ...] = _OFFICIAL_R_BASELINE_PACKAGES,
) -> dict[str, object]:
    core = {
        "python": {
            "version": str(sys.version).split()[0],
            "executable": str(sys.executable),
            "platform": str(platform.platform()),
        },
        "modules": {
            "numpy": _module_available("numpy"),
            "pandas": _module_available("pandas"),
            "torch": _module_available("torch"),
        },
        "optional_modules": {
            "shap": _module_available("shap"),
            "scikit_learn": _module_available("sklearn"),
            "optuna": _module_available("optuna"),
            "statsmodels": _module_available("statsmodels"),
            "pyarrow": _module_available("pyarrow"),
        },
    }
    rscript_ok = False
    rscript_msg = ""
    try:
        proc = subprocess.run(
            [str(rscript_bin), "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        rscript_ok = proc.returncode == 0
        txt = (proc.stdout or proc.stderr or "").strip()
        rscript_msg = txt.splitlines()[0] if txt else ""
    except Exception as e:  # pragma: no cover
        rscript_ok = False
        rscript_msg = str(e)

    core["rscript"] = {
        "available": bool(rscript_ok),
        "detail": str(rscript_msg),
        "bin": str(rscript_bin),
    }
    if check_r_baselines and rscript_ok:
        core["r_baselines"] = _r_package_status(
            rscript_bin=str(rscript_bin),
            packages=tuple(str(x) for x in packages),
            r_libs_user=_resolve_r_libs_user(r_libs_user),
        )
    elif check_r_baselines:
        core["r_baselines"] = {
            "checked": False,
            "ok": False,
            "error": "Rscript not available",
            "r_libs_user": ("" if r_libs_user is None else str(r_libs_user)),
            "packages": [],
            "libpaths": [],
        }
    return core


def _beginner_report_paths(out_dir: Path, report_json: Path | None, report_html: Path | None) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rj = Path(report_json) if report_json is not None else (out_dir / "deepmix_report.json")
    rh = Path(report_html) if report_html is not None else (out_dir / "deepmix_report.html")
    return rj, rh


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


def _core4_comparison_markdown(rows: list[dict[str, Any]]) -> str:
    header = [
        "# Core 4-Way Comparison",
        "",
        "| Rank | Model | Test MSE | Delta vs Best | Worse vs Best (%) | Train Time (s) |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    body = []
    for r in rows:
        body.append(
            "| "
            + f"{int(r['rank'])} | {str(r['model'])} | "
            + f"{float(r['mse_test']):.6f} | {float(r['delta_vs_best']):.6f} | "
            + f"{float(r['worse_than_best_pct']):.2f} | {float(r['train_time_sec']):.3f} |"
        )
    return "\n".join(header + body + [""])


def _write_core4_comparison_artifacts(
    *,
    report: dict[str, Any],
    out_dir: Path,
    prefix: str = "core4_comparison",
) -> dict[str, str]:
    import pandas as pd

    rows = _core4_comparison_rows(report)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    p_csv = out / f"{prefix}.csv"
    p_md = out / f"{prefix}.md"
    pd.DataFrame(rows).to_csv(p_csv, index=False)
    p_md.write_text(_core4_comparison_markdown(rows), encoding="utf-8")
    return {"comparison_csv": str(p_csv), "comparison_md": str(p_md)}


def _apply_gaussian_preset(ns: argparse.Namespace) -> None:
    preset = str(getattr(ns, "fit_preset", "none")).strip().lower()
    model_arch = str(getattr(ns, "model_arch", "imn")).strip().lower()
    p = int(len(getattr(ns, "exposures", []) or []))

    if bool(getattr(ns, "auto_hd", False)) and model_arch == "emt":
        if p >= 80:
            ns.hidden_dim = max(int(ns.hidden_dim), 192)
            ns.tf_layers = max(int(ns.tf_layers), 3)
            ns.epochs = max(int(ns.epochs), 320)
            ns.batch_size = max(int(ns.batch_size), 512)
            ns.emt_quantile_bins = max(int(ns.emt_quantile_bins), 8)
            ns.emt_use_vsn = True
            ns.emt_use_cnn_stem = True
            ns.emt_drop_path_rate = max(float(getattr(ns, "emt_drop_path_rate", 0.0)), 0.06)
            ns.emt_layer_scale_init = min(float(getattr(ns, "emt_layer_scale_init", 1.0)), 0.2)
            ns.deepmix_ema_decay = max(float(getattr(ns, "deepmix_ema_decay", 0.0)), 0.997)
            ns.interactions = True
        elif p >= 40:
            ns.hidden_dim = max(int(ns.hidden_dim), 128)
            ns.tf_layers = max(int(ns.tf_layers), 2)
            ns.epochs = max(int(ns.epochs), 240)
            ns.batch_size = max(int(ns.batch_size), 512)
            ns.emt_quantile_bins = max(int(ns.emt_quantile_bins), 6)
            ns.emt_use_vsn = True
            ns.emt_drop_path_rate = max(float(getattr(ns, "emt_drop_path_rate", 0.0)), 0.04)
            ns.emt_layer_scale_init = min(float(getattr(ns, "emt_layer_scale_init", 1.0)), 0.2)
            ns.deepmix_ema_decay = max(float(getattr(ns, "deepmix_ema_decay", 0.0)), 0.996)
            ns.interactions = True

    if preset == "none":
        return

    if model_arch != "emt":
        ns.model_arch = "emt"
        model_arch = "emt"

    if preset == "hd_cpu":
        ns.hidden_dim = max(int(ns.hidden_dim), 128 if p >= 40 else 96)
        ns.tf_layers = max(int(ns.tf_layers), 2)
        ns.epochs = max(int(ns.epochs), 260 if p >= 40 else 220)
        ns.batch_size = max(int(ns.batch_size), 512)
        ns.lr = min(float(ns.lr), 8e-4)
        ns.emt_quantile_bins = max(int(ns.emt_quantile_bins), 6)
        ns.emt_use_vsn = True
        ns.emt_use_cnn_stem = True
        ns.emt_drop_path_rate = max(float(getattr(ns, "emt_drop_path_rate", 0.0)), 0.05)
        ns.emt_layer_scale_init = min(float(getattr(ns, "emt_layer_scale_init", 1.0)), 0.15)
        ns.deepmix_ema_decay = max(float(getattr(ns, "deepmix_ema_decay", 0.0)), 0.997)
        ns.interactions = True
        return

    if preset == "hd_gpu":
        ns.hidden_dim = max(int(ns.hidden_dim), 256 if p >= 80 else (192 if p >= 40 else 128))
        ns.tf_layers = max(int(ns.tf_layers), 3 if p >= 40 else 2)
        ns.epochs = max(int(ns.epochs), 360 if p >= 80 else 300)
        ns.batch_size = max(int(ns.batch_size), 1024)
        ns.lr = min(float(ns.lr), 7e-4)
        ns.emt_quantile_bins = max(int(ns.emt_quantile_bins), 8)
        ns.emt_use_vsn = True
        ns.emt_use_cnn_stem = True
        ns.emt_use_cross_attention = True
        ns.emt_drop_path_rate = max(float(getattr(ns, "emt_drop_path_rate", 0.0)), 0.08)
        ns.emt_layer_scale_init = min(float(getattr(ns, "emt_layer_scale_init", 1.0)), 0.1)
        ns.deepmix_ema_decay = max(float(getattr(ns, "deepmix_ema_decay", 0.0)), 0.998)
        ns.interactions = True
        return

    if preset == "xai_balanced":
        ns.hidden_dim = max(int(ns.hidden_dim), 96)
        ns.tf_layers = max(int(ns.tf_layers), 2)
        ns.epochs = max(int(ns.epochs), 260)
        ns.batch_size = max(int(ns.batch_size), 512)
        ns.lr = min(float(ns.lr), 8e-4)
        ns.emt_quantile_bins = max(int(ns.emt_quantile_bins), 8)
        ns.emt_use_vsn = True
        ns.emt_attention_l1 = max(float(ns.emt_attention_l1), 1e-3)
        ns.emt_gate_l1 = max(float(ns.emt_gate_l1), 5e-4)
        ns.emt_drop_path_rate = max(float(getattr(ns, "emt_drop_path_rate", 0.0)), 0.03)
        ns.emt_layer_scale_init = min(float(getattr(ns, "emt_layer_scale_init", 1.0)), 0.2)
        ns.deepmix_ema_decay = max(float(getattr(ns, "deepmix_ema_decay", 0.0)), 0.996)
        ns.include_shap = True
        ns.interactions = True


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="deepmix", description="DeepMix utilities")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Check environment and optional dependencies")
    p_doc.add_argument("--json", action="store_true", help="Print doctor report as JSON")
    p_doc.add_argument("--rscript-bin", default="Rscript", help="Rscript executable path")
    p_doc.add_argument(
        "--r-libs-user",
        default=None,
        help="Optional R user library path for baseline package check/install (recommended: ~/.deepmix_r_lib)",
    )
    p_doc.add_argument(
        "--install-r-baselines",
        action="store_true",
        help="Install official R baseline packages (qgcomp, gWQS, bkmr)",
    )
    p_doc.add_argument(
        "--cran-mirror",
        default="https://cloud.r-project.org",
        help="CRAN mirror URL for R package installation",
    )

    # deepmix data ...
    p_data = sub.add_parser("data", help="Data utilities")
    sub_data = p_data.add_subparsers(dest="data_cmd", required=True)

    # deepmix data nhanes ...
    p_nhanes = sub_data.add_parser("nhanes", help="NHANES public data utilities")
    sub_nhanes = p_nhanes.add_subparsers(dest="nhanes_cmd", required=True)

    # deepmix data nhanes url ...
    p_url = sub_nhanes.add_parser("url", help="Print NHANES XPT URL for a cycle+file")
    p_url.add_argument("--cycle", required=True, help='NHANES cycle folder, e.g. "2017-2018"')
    p_url.add_argument("--file", required=True, help='NHANES file code, e.g. "DEMO_J"')

    # deepmix data nhanes download ...
    p_dl = sub_nhanes.add_parser("download", help="Download a single NHANES XPT")
    p_dl.add_argument("--cycle", required=True, help='NHANES cycle folder, e.g. "2017-2018"')
    p_dl.add_argument("--file", required=True, help='NHANES file code, e.g. "DEMO_J"')
    p_dl.add_argument(
        "--data-dir",
        default=None,
        help="Base data directory (defaults to ./data). Can also set DEEPMIX_DATA_DIR.",
    )
    p_dl.add_argument("--force", action="store_true", help="Re-download even if cached")

    # deepmix data nhanes download-manifest ...
    p_mani = sub_nhanes.add_parser("download-manifest", help="Download NHANES files from a manifest JSON")
    p_mani.add_argument("--manifest", required=True, type=Path, help="Path to a JSON list of {cycle,file}")
    p_mani.add_argument(
        "--data-dir",
        default=None,
        help="Base data directory (defaults to ./data). Can also set DEEPMIX_DATA_DIR.",
    )
    p_mani.add_argument("--force", action="store_true", help="Re-download even if cached")

    # deepmix data nhanes list-files ...
    p_list = sub_nhanes.add_parser("list-files", help="List NHANES XPT files for a component+cycle")
    p_list.add_argument(
        "--component",
        required=True,
        help='NHANES component, e.g. "Demographics", "Laboratory", "Examination", "Questionnaire", "Dietary".',
    )
    p_list.add_argument("--cycle", required=True, help='Cycle (contains begin year), e.g. "2017-2018"')
    p_list.add_argument(
        "--query",
        default=None,
        help="Optional substring filter on file code (case-insensitive), e.g. DEMO, THYROD",
    )
    p_list.add_argument("--json", action="store_true", help="Print JSON records")

    # deepmix data nhanes columns ...
    p_cols = sub_nhanes.add_parser("columns", help="Print column names for an NHANES XPT table")
    p_cols.add_argument("--cycle", required=True, help='NHANES cycle folder, e.g. "2017-2018"')
    p_cols.add_argument("--file", required=True, help='NHANES file code, e.g. "DEMO_J"')
    p_cols.add_argument(
        "--data-dir",
        default=None,
        help="Base data directory (defaults to ./data). Can also set DEEPMIX_DATA_DIR.",
    )
    p_cols.add_argument("--force", action="store_true", help="Re-download even if cached")
    p_cols.add_argument("--json", action="store_true", help="Print JSON array")

    # deepmix data nhanes merge ...
    p_merge = sub_nhanes.add_parser("merge", help="Download + merge multiple NHANES tables on SEQN")
    p_merge.add_argument("--cycle", required=True, help='NHANES cycle folder, e.g. "2017-2018"')
    p_merge.add_argument("--files", nargs="+", required=True, help="List of NHANES file codes, e.g. DEMO_J PBCD_J")
    p_merge.add_argument("--how", choices=["left", "inner", "outer"], default="left", help="Merge strategy")
    p_merge.add_argument("--prefix", action="store_true", help="Prefix non-key columns with file code")
    p_merge.add_argument(
        "--data-dir",
        default=None,
        help="Base data directory (defaults to ./data). Can also set DEEPMIX_DATA_DIR.",
    )
    p_merge.add_argument("--force", action="store_true", help="Re-download even if cached")
    p_merge.add_argument("--out", type=Path, required=True, help="Output path (.csv or .parquet)")
    p_merge.add_argument("--json", action="store_true", help="Print merge metadata as JSON")

    # deepmix report ...
    p_report = sub.add_parser("report", help="Report utilities")
    sub_report = p_report.add_subparsers(dest="report_cmd", required=True)
    p_report_i = sub_report.add_parser(
        "interactive",
        help="Generate interactive HTML report from a DeepMix JSON report",
    )
    p_report_i.add_argument("--input", type=Path, required=True, help="Input JSON report path")
    p_report_i.add_argument("--out", type=Path, required=True, help="Output HTML path")
    p_report_i.add_argument("--title", default=None, help="Optional report title")

    # deepmix eval ...
    p_eval = sub.add_parser("eval", help="Evaluation utilities")
    sub_eval = p_eval.add_subparsers(dest="eval_cmd", required=True)
    p_eval_nh = sub_eval.add_parser(
        "nhanes-summary",
        help="Summarize NHANES external-validation results from a stage26 run directory",
    )
    p_eval_nh.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Stage26 run directory containing external_seed_metrics.csv and panel_metadata.csv",
    )
    p_eval_nh.add_argument(
        "--base-dir",
        type=Path,
        default=Path("reports") / "paper_eval" / "stage26_runs",
        help="Base directory to auto-discover latest run when --run-dir is omitted",
    )
    p_eval_nh.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports") / "nhanes_generalization_summary",
        help="Output directory for summary artifacts",
    )
    p_eval_nh.add_argument("--json", action="store_true", help="Print summary JSON to stdout")

    p_eval_nh_sweep = sub_eval.add_parser(
        "nhanes-missing-sweep",
        help="Compare stage26 runs across missing-data strategies",
    )
    p_eval_nh_sweep.add_argument(
        "--run-dirs",
        nargs="*",
        default=None,
        help="Optional explicit stage26 run directories. If omitted, all runs under --base-dir are used.",
    )
    p_eval_nh_sweep.add_argument(
        "--base-dir",
        type=Path,
        default=Path("reports") / "paper_eval" / "stage26_runs",
        help="Base directory that contains stage26 run directories.",
    )
    p_eval_nh_sweep.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports") / "nhanes_missing_sweep_summary",
        help="Output directory for sweep summary artifacts",
    )
    p_eval_nh_sweep.add_argument(
        "--dashboard-html",
        type=Path,
        default=None,
        help="Optional custom dashboard HTML path (default: <out-dir>/nhanes_missing_sweep_dashboard.html)",
    )
    p_eval_nh_sweep.add_argument(
        "--dashboard-title",
        type=str,
        default="DeepMix Missing-Data Strategy Dashboard",
        help="Dashboard title",
    )
    p_eval_nh_sweep.add_argument("--json", action="store_true", help="Print summary JSON to stdout")

    p_eval_core_batch = sub_eval.add_parser(
        "nhanes-core-compare-batch",
        help="Batch-run core NHANES cases with fixed 4-way comparison (OLS/qgcomp/WQS/DeepMix)",
    )
    p_eval_core_batch.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Stage26 run directory containing panel_metadata.csv",
    )
    p_eval_core_batch.add_argument(
        "--base-dir",
        type=Path,
        default=Path("reports") / "paper_eval" / "stage26_runs",
        help="Base directory to auto-discover latest run when --run-dir is omitted",
    )
    p_eval_core_batch.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports") / "nhanes_core_compare_batch",
        help="Output directory for per-case reports and batch summary",
    )
    p_eval_core_batch.add_argument(
        "--dataset-side",
        choices=["train", "external"],
        default="train",
        help="Which per-case dataset path from panel_metadata to use",
    )
    p_eval_core_batch.add_argument("--scenarios", nargs="*", default=None, help="Optional scenario filter")
    p_eval_core_batch.add_argument("--panels", nargs="*", default=None, help="Optional panel filter")
    p_eval_core_batch.add_argument("--outcomes", nargs="*", default=None, help="Optional outcome filter")
    p_eval_core_batch.add_argument(
        "--missing-strategy",
        default="complete_case",
        choices=["complete_case", "median_impute", "median_indicator"],
        help="Missing-data handling strategy",
    )
    p_eval_core_batch.add_argument("--seed", type=int, default=0, help="Base random seed")
    p_eval_core_batch.add_argument("--epochs", type=int, default=260, help="Training epochs per case")
    p_eval_core_batch.add_argument("--device", default="auto", help='Torch device: "auto", "cuda[:index]", "mps", "cpu"')
    p_eval_core_batch.add_argument("--max-cases", type=int, default=None, help="Optional max number of cases")
    p_eval_core_batch.add_argument("--include-shap", action="store_true", help="Enable SHAP in per-case reports")
    p_eval_core_batch.add_argument("--json", action="store_true", help="Print summary JSON to stdout")

    p_eval_mix = sub_eval.add_parser(
        "mixture-benchmark",
        help="Unified simulation benchmark for LM/LMI/NM/NMI scenarios across mixture methods",
    )
    p_eval_mix.add_argument(
        "--scenarios",
        nargs="*",
        default=["LM", "LMI", "NM", "NMI"],
        help="Scenario set from {LM, LMI, NM, NMI}",
    )
    p_eval_mix.add_argument("--n-values", nargs="*", type=int, default=[100, 250, 500, 1000], help="Sample sizes")
    p_eval_mix.add_argument("--p-values", nargs="*", type=int, default=[5, 10, 15, 20], help="Exposure dimensions")
    p_eval_mix.add_argument(
        "--rho-values",
        nargs="*",
        type=float,
        default=[0.0, 0.3, 0.5, 0.75],
        help="Exposure correlation levels (Toeplitz)",
    )
    p_eval_mix.add_argument("--replications", type=int, default=20, help="Replications per (scenario,n,p,rho)")
    p_eval_mix.add_argument("--k", type=int, default=3, help="Number of confounders")
    p_eval_mix.add_argument("--noise-sd", type=float, default=1.0, help="Outcome noise standard deviation")
    p_eval_mix.add_argument("--test-frac", type=float, default=0.2, help="Test fraction")
    p_eval_mix.add_argument(
        "--counteracting-effects",
        action="store_true",
        help="Use bidirectional/counteracting linear effects in LM/LMI scenarios",
    )
    p_eval_mix.add_argument("--q-bins", type=int, default=4, help="Quantile bins for qgcomp/WQS")
    p_eval_mix.add_argument(
        "--qgcomp-backend",
        choices=["simplified", "official_r"],
        default="simplified",
        help="qgcomp backend for benchmark",
    )
    p_eval_mix.add_argument("--qgcomp-rscript-bin", default="Rscript", help="Rscript executable for qgcomp official backend")
    p_eval_mix.add_argument(
        "--wqs-backend",
        choices=["simplified", "official_r"],
        default="simplified",
        help="WQS backend for benchmark",
    )
    p_eval_mix.add_argument("--wqs-official-b", type=int, default=100, help="Bootstrap count for gWQS official backend")
    p_eval_mix.add_argument(
        "--wqs-official-validation",
        type=float,
        default=0.4,
        help="Validation split ratio for gWQS official backend",
    )
    p_eval_mix.add_argument("--wqs-official-rh", type=int, default=1, help="Repeated holdouts for gWQS official backend")
    p_eval_mix.add_argument("--wqs-rscript-bin", default="Rscript", help="Rscript executable for WQS official backend")
    p_eval_mix.add_argument(
        "--deepmix-arch",
        choices=["imn", "emt", "auto_dual"],
        default="auto_dual",
        help="DeepMix architecture for benchmark",
    )
    p_eval_mix.add_argument("--deepmix-epochs", type=int, default=120, help="DeepMix epochs")
    p_eval_mix.add_argument("--deepmix-hidden-dim", type=int, default=64, help="DeepMix hidden dimension")
    p_eval_mix.add_argument("--deepmix-lr", type=float, default=8e-4, help="DeepMix learning rate")
    p_eval_mix.add_argument("--deepmix-batch-size", type=int, default=256, help="DeepMix batch size")
    p_eval_mix.add_argument("--deepmix-weight-decay", type=float, default=1e-6, help="DeepMix weight decay")
    p_eval_mix.add_argument("--deepmix-patience", type=int, default=20, help="Early stopping patience for DeepMix")
    p_eval_mix.add_argument("--deepmix-min-delta", type=float, default=0.0, help="Minimum validation improvement for DeepMix early stopping")
    p_eval_mix.add_argument("--deepmix-device", default="auto", help='Torch device: "auto", "cuda[:index]", "mps", "cpu"')
    p_eval_mix.add_argument("--include-elastic-net", action="store_true", help="Include Elastic Net baseline (requires scikit-learn)")
    p_eval_mix.add_argument("--include-super-learner", action="store_true", help="Include Super Learner proxy baseline (OOF stacking over classical learners)")
    p_eval_mix.add_argument("--super-learner-folds", type=int, default=5, help="OOF folds for Super Learner proxy")
    p_eval_mix.add_argument("--super-learner-alpha", type=float, default=1.0, help="Ridge alpha for Super Learner meta-learner")
    p_eval_mix.add_argument("--include-bkmr", action="store_true", help="Include BKMR baseline (R bkmr package)")
    p_eval_mix.add_argument("--bkmr-iter", type=int, default=300, help="BKMR iterations")
    p_eval_mix.add_argument("--bkmr-train-max-n", type=int, default=800, help="BKMR max train n")
    p_eval_mix.add_argument("--bkmr-sel-start", type=int, default=None, help="BKMR posterior start")
    p_eval_mix.add_argument("--bkmr-sel-step", type=int, default=10, help="BKMR thinning step")
    p_eval_mix.add_argument("--bkmr-rscript-bin", default="Rscript", help="Rscript executable for BKMR")
    p_eval_mix.add_argument("--include-bart", action="store_true", help="Include BART baseline via R dbarts package")
    p_eval_mix.add_argument("--bart-n-trees", type=int, default=200, help="BART number of trees")
    p_eval_mix.add_argument("--bart-n-skip", type=int, default=200, help="BART burn-in draws")
    p_eval_mix.add_argument("--bart-n-post", type=int, default=600, help="BART posterior draws")
    p_eval_mix.add_argument("--bart-keep-every", type=int, default=1, help="BART thinning keep interval")
    p_eval_mix.add_argument("--bart-rscript-bin", default="Rscript", help="Rscript executable for BART baseline")
    p_eval_mix.add_argument(
        "--optional-baseline-fail-fast",
        action="store_true",
        help="Fail immediately if optional baselines (BKMR/BART/Super Learner) error",
    )
    p_eval_mix.add_argument(
        "--out",
        type=Path,
        default=Path("reports") / "mixture_benchmark" / "benchmark_report.json",
        help="Output JSON report path",
    )
    p_eval_mix.add_argument("--json", action="store_true", help="Print summary JSON to stdout")

    p_eval_full = sub_eval.add_parser(
        "full-benchmark-profile",
        help="Run paper-oriented full benchmark profile (simulation + type1 + scalability + optional NHANES/NIEHS)",
    )
    p_eval_full.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports") / "full_benchmark_profile",
        help="Output directory for profile artifacts",
    )
    p_eval_full.add_argument("--seed", type=int, default=0, help="Base random seed")
    p_eval_full.add_argument("--deepmix-device", default="auto", help='Torch device: "auto", "cuda[:index]", "mps", "cpu"')
    p_eval_full.add_argument("--no-unified-sim", action="store_true", help="Skip unified LM/LMI/NM/NMI simulation benchmark")
    p_eval_full.add_argument("--no-type1", action="store_true", help="Skip Type I error simulation")
    p_eval_full.add_argument("--no-scalability", action="store_true", help="Skip high-dimensional scalability simulation")
    p_eval_full.add_argument("--run-nhanes-core", action="store_true", help="Run NHANES core compare batch section")
    p_eval_full.add_argument("--nhanes-run-dir", type=Path, default=None, help="Optional explicit stage26 run directory")
    p_eval_full.add_argument(
        "--nhanes-base-dir",
        type=Path,
        default=Path("reports") / "paper_eval" / "stage26_runs",
        help="Base dir for NHANES stage26 runs",
    )
    p_eval_full.add_argument(
        "--niehs-cases-json",
        type=Path,
        default=None,
        help="Optional NIEHS case-spec JSON path. Each case needs: data_path,outcome,exposures[,confounders,entity_id_col,name]",
    )
    p_eval_full.add_argument("--unified-replications", type=int, default=20, help="Replications per unified simulation cell")
    p_eval_full.add_argument(
        "--unified-scenarios",
        nargs="*",
        default=["LM", "LMI", "NM", "NMI"],
        help="Scenario set from {LM, LMI, NM, NMI} for unified simulation",
    )
    p_eval_full.add_argument("--unified-n-values", nargs="*", type=int, default=[100, 250, 500, 1000], help="Sample sizes for unified simulation")
    p_eval_full.add_argument("--unified-p-values", nargs="*", type=int, default=[5, 10, 15, 20], help="Exposure dimensions for unified simulation")
    p_eval_full.add_argument("--unified-rho-values", nargs="*", type=float, default=[0.3, 0.75], help="Correlation levels for unified simulation")
    p_eval_full.add_argument("--unified-k", type=int, default=3, help="Number of confounders in unified simulation")
    p_eval_full.add_argument("--unified-noise-sd", type=float, default=1.0, help="Noise SD in unified simulation")
    p_eval_full.add_argument("--unified-test-frac", type=float, default=0.2, help="Test fraction in unified simulation")
    p_eval_full.add_argument(
        "--unified-deepmix-arch",
        choices=["imn", "emt", "auto_dual"],
        default="auto_dual",
        help="DeepMix architecture for unified simulation (auto_dual trains IMN+EMT and selects by validation)",
    )
    p_eval_full.add_argument("--unified-deepmix-epochs", type=int, default=120, help="DeepMix epochs in unified simulation")
    p_eval_full.add_argument("--unified-deepmix-hidden-dim", type=int, default=64, help="DeepMix hidden dim in unified simulation")
    p_eval_full.add_argument("--unified-deepmix-patience", type=int, default=20, help="DeepMix early stopping patience in unified simulation")
    p_eval_full.add_argument("--unified-deepmix-min-delta", type=float, default=0.0, help="DeepMix early stopping min-delta in unified simulation")
    p_eval_full.add_argument("--unified-verbose", action="store_true", help="Print per-cell progress logs for unified simulation")
    p_eval_full.add_argument("--type1-replications", type=int, default=200, help="Replications for Type I simulation")
    p_eval_full.add_argument("--scalability-seeds", type=int, default=5, help="Seed count for scalability simulation")
    p_eval_full.add_argument(
        "--qgcomp-backend",
        choices=["simplified", "official_r"],
        default="official_r",
        help="qgcomp backend for unified simulation section",
    )
    p_eval_full.add_argument("--qgcomp-rscript-bin", default="Rscript", help="Rscript executable for qgcomp official backend")
    p_eval_full.add_argument(
        "--wqs-backend",
        choices=["simplified", "official_r"],
        default="official_r",
        help="WQS backend for unified simulation section",
    )
    p_eval_full.add_argument("--wqs-official-b", type=int, default=100, help="Bootstrap count for gWQS official backend")
    p_eval_full.add_argument(
        "--wqs-official-validation",
        type=float,
        default=0.4,
        help="Validation split ratio for gWQS official backend",
    )
    p_eval_full.add_argument("--wqs-official-rh", type=int, default=1, help="Repeated holdouts for gWQS official backend")
    p_eval_full.add_argument("--wqs-rscript-bin", default="Rscript", help="Rscript executable for WQS official backend")
    p_eval_full.add_argument("--include-bkmr", action="store_true", help="Enable BKMR in unified simulation and NIEHS section")
    p_eval_full.add_argument("--bkmr-iter", type=int, default=300, help="BKMR iterations in unified simulation")
    p_eval_full.add_argument("--bkmr-train-max-n", type=int, default=800, help="BKMR max train n in unified simulation")
    p_eval_full.add_argument("--include-bart", action="store_true", help="Enable BART in unified simulation")
    p_eval_full.add_argument("--include-elastic-net", action="store_true", help="Enable Elastic Net in unified simulation")
    p_eval_full.add_argument("--include-super-learner", action="store_true", help="Enable Super Learner proxy in unified simulation")
    p_eval_full.add_argument("--json", action="store_true", help="Print profile summary JSON to stdout")

    # deepmix poc ...
    p_poc = sub.add_parser("poc", help="Proof-of-concept runners")
    sub_poc = p_poc.add_subparsers(dest="poc_cmd", required=True)

    # deepmix poc s1 ...
    p_s1 = sub_poc.add_parser("s1", help="Simulation S1 (linear additive, same direction) POC")
    p_s1.add_argument("--n", type=int, default=2000, help="Sample size")
    p_s1.add_argument("--p", type=int, default=10, help="Number of exposures")
    p_s1.add_argument("--k", type=int, default=3, help="Number of confounders")
    p_s1.add_argument("--seed", type=int, default=0, help="Random seed")
    p_s1.add_argument("--rho", type=float, default=0.3, help="Exposure correlation (toeplitz)")
    p_s1.add_argument("--noise-sd", type=float, default=1.0, help="Outcome noise std dev")
    p_s1.add_argument("--epochs", type=int, default=200, help="DeepMix training epochs")
    p_s1.add_argument("--lr", type=float, default=1e-3, help="DeepMix learning rate")
    p_s1.add_argument("--batch-size", type=int, default=256, help="DeepMix batch size")
    p_s1.add_argument("--q", type=int, default=4, help="qg-comp quantiles")
    p_s1.add_argument(
        "--device",
        default="auto",
        help='Torch device: "auto", "cuda[:index]", "mps", "cpu" (if available)',
    )
    p_s1.add_argument("--out", type=Path, default=None, help="Optional output JSON report path")
    p_s1.add_argument("--json", action="store_true", help="Print report JSON to stdout")

    # deepmix poc s3 ...
    p_s3 = sub_poc.add_parser("s3", help="Simulation S3 (nonlinear additive / quadratic) POC")
    p_s3.add_argument("--n", type=int, default=2000, help="Sample size")
    p_s3.add_argument("--p", type=int, default=10, help="Number of exposures")
    p_s3.add_argument("--k", type=int, default=3, help="Number of confounders")
    p_s3.add_argument("--seed", type=int, default=0, help="Random seed")
    p_s3.add_argument("--rho", type=float, default=0.3, help="Exposure correlation (toeplitz)")
    p_s3.add_argument("--noise-sd", type=float, default=1.0, help="Outcome noise std dev")
    p_s3.add_argument("--epochs", type=int, default=300, help="DeepMix training epochs")
    p_s3.add_argument("--lr", type=float, default=1e-3, help="DeepMix learning rate")
    p_s3.add_argument("--batch-size", type=int, default=256, help="DeepMix batch size")
    p_s3.add_argument("--q", type=int, default=4, help="qg-comp quantiles")
    p_s3.add_argument(
        "--device",
        default="auto",
        help='Torch device: "auto", "cuda[:index]", "mps", "cpu" (if available)',
    )
    p_s3.add_argument("--out", type=Path, default=None, help="Optional output JSON report path")
    p_s3.add_argument("--json", action="store_true", help="Print report JSON to stdout")

    # deepmix poc s4 ...
    p_s4 = sub_poc.add_parser("s4", help="Simulation S4 (nonlinear + interactions) POC")
    p_s4.add_argument("--n", type=int, default=2000, help="Sample size")
    p_s4.add_argument("--p", type=int, default=10, help="Number of exposures")
    p_s4.add_argument("--k", type=int, default=3, help="Number of confounders")
    p_s4.add_argument("--seed", type=int, default=0, help="Random seed")
    p_s4.add_argument("--rho", type=float, default=0.3, help="Exposure correlation (toeplitz)")
    p_s4.add_argument("--noise-sd", type=float, default=1.0, help="Outcome noise std dev")
    p_s4.add_argument("--n-interactions", type=int, default=3, help="Number of true interaction pairs")
    p_s4.add_argument("--epochs", type=int, default=400, help="DeepMix training epochs")
    p_s4.add_argument("--lr", type=float, default=1e-3, help="DeepMix learning rate")
    p_s4.add_argument("--batch-size", type=int, default=256, help="DeepMix batch size")
    p_s4.add_argument("--q", type=int, default=4, help="qg-comp quantiles")
    p_s4.add_argument(
        "--device",
        default="auto",
        help='Torch device: "auto", "cuda[:index]", "mps", "cpu" (if available)',
    )
    p_s4.add_argument("--out", type=Path, default=None, help="Optional output JSON report path")
    p_s4.add_argument("--json", action="store_true", help="Print report JSON to stdout")

    # deepmix fit ...
    p_fit = sub.add_parser("fit", help="Fit DeepMix to tabular data")
    sub_fit = p_fit.add_subparsers(dest="fit_cmd", required=True)

    # deepmix fit gaussian ...
    p_fit_g = sub_fit.add_parser("gaussian", help="Continuous outcome regression (MSE)")
    p_fit_g.add_argument("--data", type=Path, required=True, help="Input dataset (.csv or .parquet)")
    p_fit_g.add_argument("--outcome", required=True, help="Outcome column name")
    p_fit_g.add_argument("--exposures", nargs="+", required=True, help="Exposure column names")
    p_fit_g.add_argument("--confounders", nargs="*", default=[], help="Optional confounder column names")
    p_fit_g.add_argument("--interactions", action="store_true", help="Enable pairwise interaction module")
    p_fit_g.add_argument("--no-standardize", action="store_true", help="Disable feature standardization")
    p_fit_g.add_argument("--no-dropna", action="store_true", help="Disable dropping rows with NA in used columns")
    p_fit_g.add_argument("--test-frac", type=float, default=0.2, help="Test fraction")
    p_fit_g.add_argument("--seed", type=int, default=0, help="Random seed")
    p_fit_g.add_argument("--epochs", type=int, default=500, help="DeepMix epochs")
    p_fit_g.add_argument("--lr", type=float, default=1e-3, help="DeepMix learning rate")
    p_fit_g.add_argument("--batch-size", type=int, default=256, help="DeepMix batch size")
    p_fit_g.add_argument("--weight-decay", type=float, default=0.0, help="DeepMix Adam weight decay")
    p_fit_g.add_argument("--hidden-dim", type=int, default=32, help="Exposure subnet hidden dim")
    p_fit_g.add_argument(
        "--model-arch",
        default="imn",
        choices=["imn", "emt"],
        help="Model architecture: IMN (current default) or EMT (mixture transformer)",
    )
    p_fit_g.add_argument(
        "--fit-preset",
        default="none",
        choices=["none", "hd_cpu", "hd_gpu", "xai_balanced"],
        help="Preset for high-dimensional/generalization-oriented EMT settings",
    )
    p_fit_g.add_argument("--auto-hd", action="store_true", help="Auto-scale EMT width/depth when exposure dimension is high")
    p_fit_g.add_argument("--exposure-dropout", type=float, default=0.0, help="Exposure subnet dropout for regularization/MC dropout")
    p_fit_g.add_argument("--mc-dropout-samples", type=int, default=0, help="MC dropout samples for predictive uncertainty (requires exposure-dropout > 0)")
    p_fit_g.add_argument("--tf-heads", type=int, default=4, help="EMT attention heads")
    p_fit_g.add_argument("--tf-layers", type=int, default=2, help="EMT transformer blocks")
    p_fit_g.add_argument("--tf-ff-mult", type=float, default=2.0, help="EMT FFN expansion multiplier")
    p_fit_g.add_argument("--tf-dropout", type=float, default=0.1, help="EMT dropout")
    p_fit_g.add_argument("--emt-drop-path-rate", type=float, default=0.0, help="EMT stochastic-depth drop-path rate in [0,1)")
    p_fit_g.add_argument("--emt-layer-scale-init", type=float, default=1.0, help="EMT LayerScale init (<=1; 1 keeps standard residual scale)")
    p_fit_g.add_argument("--deepmix-ema-decay", type=float, default=0.0, help="EMA decay for model weights during training (0 disables)")
    p_fit_g.add_argument("--deepmix-ensemble-members", type=int, default=1, help="Number of independently seeded DeepMix members (>=1)")
    p_fit_g.add_argument("--deepmix-ensemble-seed-step", type=int, default=17, help="Seed increment between DeepMix ensemble members")
    p_fit_g.add_argument("--deepmix-model-soup", action="store_true", help="Enable parameter-averaged model soup across DeepMix ensemble members")
    p_fit_g.add_argument("--stacking-enable", action="store_true", help="Enable leakage-safe OOF stacking meta-model over baselines (and optional DeepMix)")
    p_fit_g.add_argument("--stacking-folds", type=int, default=5, help="Number of OOF folds for stacking (>=2)")
    p_fit_g.add_argument("--stacking-meta-alpha", type=float, default=1.0, help="Ridge alpha for stacking meta-model (>=0)")
    p_fit_g.add_argument("--stacking-deepmix-epochs", type=int, default=None, help="Optional epochs for fold-local DeepMix in stacking")
    p_fit_g.add_argument("--stacking-no-deepmix", action="store_true", help="Exclude DeepMix from stacking base learners (use OLS/qgcomp/WQS only)")
    p_fit_g.add_argument("--entity-id-col", default=None, help="Optional entity/subject identifier for group-aware split and leakage guard")
    p_fit_g.add_argument("--strict-no-leakage", action="store_true", help="Fail fast when leakage-safe split/stacking constraints cannot be satisfied")
    p_fit_g.add_argument("--external-pretrain-paths", nargs="*", type=Path, default=None, help="Optional external datasets for additional pretraining pool")
    p_fit_g.add_argument(
        "--external-pretrain-val-frac",
        type=float,
        default=0.1,
        help="Validation fraction for external pretraining pool split in (0,1)",
    )
    p_fit_g.add_argument("--emt-quantile-bins", type=int, default=1, help="EMT quantile tokenizer bins (>=1, 1 disables binning)")
    p_fit_g.add_argument("--emt-use-vsn", action="store_true", help="Enable EMT variable selection gating network")
    p_fit_g.add_argument("--emt-vsn-hidden", type=int, default=32, help="EMT VSN hidden width")
    p_fit_g.add_argument("--emt-attention-l1", type=float, default=0.0, help="L1 penalty on EMT attention weights")
    p_fit_g.add_argument("--emt-gate-l1", type=float, default=0.0, help="L1 penalty on EMT VSN gates")
    p_fit_g.add_argument("--emt-monotonicity", type=float, default=0.0, help="Monotonicity penalty weight for EMT")
    p_fit_g.add_argument("--emt-monotonicity-delta", type=float, default=0.05, help="Exposure shift for monotonicity penalty")
    p_fit_g.add_argument("--emt-use-cnn-stem", action="store_true", help="Enable EMT 1D-CNN stem before transformer blocks")
    p_fit_g.add_argument("--emt-cnn-kernel-size", type=int, default=3, help="EMT CNN stem kernel size (odd)")
    p_fit_g.add_argument("--emt-use-cross-attention", action="store_true", help="Enable EMT cross-attention from confounders to exposure tokens")
    p_fit_g.add_argument("--chemical-descriptor-csv", type=Path, default=None, help="Optional chemical descriptor CSV (rows keyed by exposure)")
    p_fit_g.add_argument("--descriptor-id-col", default="exposure", help="Descriptor CSV exposure-id column")
    p_fit_g.add_argument("--descriptor-cols", nargs="*", default=None, help="Optional descriptor columns to use (default: all numeric except id)")
    p_fit_g.add_argument("--q", type=int, default=4, help="qg-comp quantiles")
    p_fit_g.add_argument(
        "--wqs-direction",
        default="auto",
        choices=["auto", "positive", "negative"],
        help="WQS mixture direction",
    )
    p_fit_g.add_argument(
        "--qgcomp-backend",
        default="simplified",
        choices=["simplified", "official_r"],
        help="qgcomp backend: internal simplified baseline or official R qgcomp package",
    )
    p_fit_g.add_argument(
        "--qgcomp-rscript-bin",
        default="Rscript",
        help="Rscript executable path for qgcomp official backend",
    )
    p_fit_g.add_argument(
        "--wqs-backend",
        default="simplified",
        choices=["simplified", "official_r"],
        help="WQS backend: internal simplified baseline or official R gWQS package",
    )
    p_fit_g.add_argument(
        "--wqs-rscript-bin",
        default="Rscript",
        help="Rscript executable path for WQS official backend",
    )
    p_fit_g.add_argument("--wqs-official-b", type=int, default=100, help="gWQS bootstrap iterations (official backend)")
    p_fit_g.add_argument(
        "--wqs-official-validation",
        type=float,
        default=0.6,
        help="gWQS validation split fraction in (0,1) (official backend)",
    )
    p_fit_g.add_argument("--wqs-official-rh", type=int, default=1, help="gWQS repeated holdout count (official backend)")
    p_fit_g.add_argument(
        "--official-baseline-fail-fast",
        action="store_true",
        help="Fail immediately if official qgcomp/WQS backend execution fails",
    )
    p_fit_g.add_argument("--device", default="auto", help='Torch device: "auto", "cuda[:index]", "mps", "cpu"')
    p_fit_g.add_argument("--optuna", action="store_true", help="Enable Optuna hyperparameter tuning with k-fold CV")
    p_fit_g.add_argument("--optuna-trials", type=int, default=15, help="Number of Optuna trials")
    p_fit_g.add_argument("--optuna-cv-folds", type=int, default=5, help="CV folds for Optuna objective")
    p_fit_g.add_argument("--optuna-timeout-sec", type=float, default=None, help="Optional Optuna timeout (seconds)")
    p_fit_g.add_argument("--optuna-epochs", type=int, default=None, help="Optional per-fold epochs during Optuna")
    p_fit_g.add_argument(
        "--optuna-weighted-metric",
        action="store_true",
        help="Use weighted MSE for Optuna objective when sample weights are provided",
    )
    p_fit_g.add_argument("--no-linear-head", action="store_true", help="Disable OLS linear head + residual DeepMix")
    p_fit_g.add_argument("--val-frac", type=float, default=0.15, help="Validation split fraction (inside train) for early stopping")
    p_fit_g.add_argument("--early-stopping-patience", type=int, default=30, help="Early stopping patience (epochs)")
    p_fit_g.add_argument("--early-stopping-min-delta", type=float, default=0.0, help="Minimum validation improvement to reset patience")
    p_fit_g.add_argument("--sample-weight-col", default=None, help="Optional sample-weight column (e.g., DEMO_J__WTMEC2YR)")
    p_fit_g.add_argument("--sample-weight-clip-tail", type=float, default=0.01, help="Tail quantile for clipping train/test sample weights")
    p_fit_g.add_argument("--exposure-winsorize-tail", type=float, default=0.0, help="Tail quantile for clipping exposure outliers")
    p_fit_g.add_argument("--exposure-log1p", action="store_true", help="Apply log1p(max(x,0)) to exposures before standardization")
    p_fit_g.add_argument(
        "--missing-strategy",
        default="complete_case",
        choices=["complete_case", "median_impute", "median_indicator"],
        help="How to handle missing exposure/confounder values",
    )
    p_fit_g.add_argument("--ml-baselines", action="store_true", help="Run additional ML baselines (RandomForest + HistGBM)")
    p_fit_g.add_argument("--rf-n-estimators", type=int, default=600, help="RandomForest number of trees")
    p_fit_g.add_argument("--rf-max-depth", type=int, default=None, help="RandomForest max depth (default: None)")
    p_fit_g.add_argument("--rf-min-samples-leaf", type=int, default=1, help="RandomForest min samples per leaf")
    p_fit_g.add_argument("--rf-perm-repeats", type=int, default=8, help="Permutation importance repeats for RF")
    p_fit_g.add_argument(
        "--include-shap",
        action="store_true",
        help="Compute SHAP explainability (DeepMix; and RF TreeSHAP when --ml-baselines is enabled)",
    )
    p_fit_g.add_argument("--shap-max-samples", type=int, default=500, help="Maximum test samples for SHAP")
    p_fit_g.add_argument(
        "--shap-background-samples",
        type=int,
        default=100,
        help="Maximum train background samples for SHAP explainers",
    )
    p_fit_g.add_argument(
        "--shap-kernel-nsamples",
        type=int,
        default=200,
        help="Kernel SHAP nsamples budget (used for non-differentiable tokenizers)",
    )
    p_fit_g.add_argument(
        "--deepmix-shap-method",
        default="auto",
        choices=["auto", "gradient", "kernel"],
        help="DeepMix SHAP backend",
    )
    p_fit_g.add_argument(
        "--importance-permutation",
        action="store_true",
        help="Run permutation-based DeepMix importance significance test (delta MSE + p-value)",
    )
    p_fit_g.add_argument(
        "--importance-permutation-repeats",
        type=int,
        default=120,
        help="Permutation repeats per exposure for importance significance",
    )
    p_fit_g.add_argument(
        "--importance-alpha",
        type=float,
        default=0.05,
        help="Significance level for permutation-importance selection",
    )
    p_fit_g.add_argument("--dose-response", action="store_true", help="Export 1D per-exposure dose-response curves")
    p_fit_g.add_argument("--dose-response-grid", type=int, default=41, help="Grid size for dose-response curves")
    p_fit_g.add_argument("--interaction-surface", action="store_true", help="Export 2D surface for top interaction pairs")
    p_fit_g.add_argument("--interaction-surface-grid", type=int, default=21, help="Grid resolution for interaction surfaces")
    p_fit_g.add_argument("--interaction-surface-topk", type=int, default=1, help="Number of top interaction pairs to export")
    p_fit_g.add_argument("--bkmr-baseline", action="store_true", help="Run BKMR baseline through R bkmr package")
    p_fit_g.add_argument("--bkmr-iter", type=int, default=600, help="BKMR MCMC iterations")
    p_fit_g.add_argument("--bkmr-train-max-n", type=int, default=800, help="Max training n for BKMR baseline")
    p_fit_g.add_argument("--bkmr-sel-start", type=int, default=None, help="BKMR posterior sample start iteration (default: iter/2)")
    p_fit_g.add_argument("--bkmr-sel-step", type=int, default=10, help="BKMR posterior sample thinning step")
    p_fit_g.add_argument("--bkmr-rscript-bin", default="Rscript", help="Rscript executable path for BKMR baseline")
    p_fit_g.add_argument("--bqmr-proxy", action="store_true", help="Run BQMR proxy baseline (quantile regression on quantized mixture)")
    p_fit_g.add_argument("--bqmr-quantile", type=float, default=0.5, help="Target quantile for BQMR proxy")
    p_fit_g.add_argument("--bqmr-bayes", action="store_true", help="Run Bayesian BQMR baseline via R bayesQR")
    p_fit_g.add_argument("--bqmr-bayes-ndraw", type=int, default=4000, help="Posterior draws for bayesQR baseline")
    p_fit_g.add_argument("--bqmr-bayes-keep", type=int, default=20, help="Thinning keep interval for bayesQR baseline")
    p_fit_g.add_argument("--bqmr-bayes-rscript-bin", default="Rscript", help="Rscript executable path for bayesQR baseline")
    p_fit_g.add_argument("--missing-robustness", action="store_true", help="Evaluate robustness under MCAR exposure missingness")
    p_fit_g.add_argument("--missing-rates", nargs="*", type=float, default=[0.1, 0.2, 0.3], help="Missingness rates for robustness evaluation")
    p_fit_g.add_argument("--missing-repeats", type=int, default=5, help="Monte Carlo repeats per missingness rate")
    p_fit_g.add_argument("--noise-robustness", action="store_true", help="Evaluate robustness under additive Gaussian exposure noise")
    p_fit_g.add_argument("--noise-sigmas", nargs="*", type=float, default=[0.05, 0.1, 0.2], help="Noise std values for robustness evaluation")
    p_fit_g.add_argument("--noise-repeats", type=int, default=5, help="Monte Carlo repeats per noise sigma")
    p_fit_g.add_argument("--fairness-eval", action="store_true", help="Compute group fairness metrics (DPD/EOD) on binarized outcome")
    p_fit_g.add_argument("--fairness-sensitive-cols", nargs="*", default=None, help="Sensitive columns for fairness audit (default: confounders)")
    p_fit_g.add_argument("--fairness-label-quantile", type=float, default=0.75, help="Outcome quantile used as binary label threshold")
    p_fit_g.add_argument("--fairness-positive-below", action="store_true", help="Define positive label as y <= threshold (default: y >= threshold)")
    p_fit_g.add_argument("--fairness-min-group-n", type=int, default=50, help="Minimum group size for fairness metrics")
    p_fit_g.add_argument(
        "--fairness-mitigation",
        choices=["none", "group_threshold"],
        default="none",
        help="Optional fairness post-processing method",
    )
    p_fit_g.add_argument(
        "--fairness-mitigation-models",
        nargs="*",
        default=None,
        help="Models to post-process for fairness mitigation (default: deepmix)",
    )
    p_fit_g.add_argument(
        "--fairness-mitigation-grid-size",
        type=int,
        default=31,
        help="Threshold candidate grid size for fairness mitigation",
    )
    p_fit_g.add_argument(
        "--fairness-mitigation-max-iters",
        type=int,
        default=4,
        help="Coordinate-descent iterations for fairness mitigation",
    )
    p_fit_g.add_argument(
        "--fairness-mitigation-error-weight",
        type=float,
        default=0.25,
        help="Classification-error weight in fairness mitigation objective",
    )
    p_fit_g.add_argument(
        "--fairness-mitigation-dpd-weight",
        type=float,
        default=1.0,
        help="DPD weight in fairness mitigation objective",
    )
    p_fit_g.add_argument(
        "--fairness-mitigation-eod-weight",
        type=float,
        default=1.0,
        help="EOD weight in fairness mitigation objective",
    )
    p_fit_g.add_argument("--pretrain-epochs", type=int, default=0, help="Optional pretraining epochs before fine-tuning")
    p_fit_g.add_argument("--pretrain-lr", type=float, default=None, help="Optional pretraining learning rate")
    p_fit_g.add_argument("--pretrain-weight-decay", type=float, default=None, help="Optional pretraining weight decay")
    p_fit_g.add_argument(
        "--pretrain-mode",
        default="standard",
        choices=["standard", "repr_probe"],
        help="Pretrain strategy: standard or representation-pretrain + probe-first fine-tune",
    )
    p_fit_g.add_argument("--pretrain-probe-epochs", type=int, default=60, help="Probe-stage epochs for repr_probe mode")
    p_fit_g.add_argument("--pretrain-probe-lr", type=float, default=None, help="Probe-stage learning rate for repr_probe mode")
    p_fit_g.add_argument("--finetune-train-max-n", type=int, default=None, help="Optional max training n for fine-tune stage (uses remainder for pretraining)")
    p_fit_g.add_argument("--no-causal-dr", action="store_true", help="Disable one-step doubly robust shift estimate")
    p_fit_g.add_argument(
        "--causal-delta",
        type=float,
        default=0.5,
        help="Shift size for causal DR estimand (per exposure; standardized units if standardization is on)",
    )
    p_fit_g.add_argument(
        "--causal-ratio-clip",
        type=float,
        default=100.0,
        help="Clip bound for density ratio H=g(X-delta|C)/g(X|C)",
    )
    p_fit_g.add_argument(
        "--interactive-report-out",
        type=Path,
        default=None,
        help="Optional output HTML path for interactive report",
    )
    p_fit_g.add_argument(
        "--report-title",
        default=None,
        help="Optional title for interactive report",
    )
    p_fit_g.add_argument(
        "--comparison-out-dir",
        type=Path,
        default=None,
        help="Optional directory to write core 4-way comparison artifacts (CSV/Markdown)",
    )
    p_fit_g.add_argument("--out", type=Path, default=None, help="Write JSON report to this path")
    p_fit_g.add_argument("--json", action="store_true", help="Print JSON report to stdout")

    # deepmix fit beginner ...
    p_fit_b = sub_fit.add_parser(
        "beginner",
        help="Beginner-friendly one-command run (fit + interactive HTML report)",
    )
    p_fit_b.add_argument("--data", type=Path, required=True, help="Input dataset (.csv or .parquet)")
    p_fit_b.add_argument("--outcome", required=True, help="Outcome column name")
    p_fit_b.add_argument("--exposures", nargs="+", required=True, help="Exposure column names")
    p_fit_b.add_argument("--confounders", nargs="*", default=[], help="Optional confounder column names")
    p_fit_b.add_argument("--out-dir", type=Path, default=Path("reports") / "beginner_run", help="Output directory")
    p_fit_b.add_argument("--report-json", type=Path, default=None, help="Optional custom JSON report path")
    p_fit_b.add_argument("--report-html", type=Path, default=None, help="Optional custom HTML report path")
    p_fit_b.add_argument("--title", default="DeepMix Beginner Report", help="Report title")
    p_fit_b.add_argument("--seed", type=int, default=0, help="Random seed")
    p_fit_b.add_argument("--epochs", type=int, default=260, help="Training epochs")
    p_fit_b.add_argument("--test-frac", type=float, default=0.2, help="Test fraction")
    p_fit_b.add_argument("--device", default="auto", help='Torch device: "auto", "cuda[:index]", "mps", "cpu"')
    p_fit_b.add_argument(
        "--missing-strategy",
        default="complete_case",
        choices=["complete_case", "median_impute", "median_indicator"],
        help="How to handle missing exposure/confounder values",
    )
    p_fit_b.add_argument("--official-baselines", action="store_true", help="Use official R qgcomp/gWQS backends for baseline comparison")
    p_fit_b.add_argument("--official-rscript-bin", default="Rscript", help="Rscript executable path for official qgcomp/gWQS backends")
    p_fit_b.add_argument("--wqs-official-b", type=int, default=100, help="gWQS bootstrap iterations (official backend)")
    p_fit_b.add_argument("--wqs-official-validation", type=float, default=0.6, help="gWQS validation split fraction in (0,1) (official backend)")
    p_fit_b.add_argument("--wqs-official-rh", type=int, default=1, help="gWQS repeated holdout count (official backend)")
    p_fit_b.add_argument("--official-baseline-fail-fast", action="store_true", help="Fail immediately if official qgcomp/gWQS backend fails")
    p_fit_b.add_argument("--skip-shap", action="store_true", help="Skip SHAP explainability to run faster")
    p_fit_b.add_argument("--json", action="store_true", help="Print JSON report to stdout")

    # deepmix fit compare ...
    p_fit_c = sub_fit.add_parser(
        "compare",
        help="Always run OLS/qgcomp/WQS/DeepMix and write easy comparison outputs",
    )
    p_fit_c.add_argument("--data", type=Path, required=True, help="Input dataset (.csv or .parquet)")
    p_fit_c.add_argument("--outcome", required=True, help="Outcome column name")
    p_fit_c.add_argument("--exposures", nargs="+", required=True, help="Exposure column names")
    p_fit_c.add_argument("--confounders", nargs="*", default=[], help="Optional confounder column names")
    p_fit_c.add_argument("--out-dir", type=Path, default=Path("reports") / "compare_run", help="Output directory")
    p_fit_c.add_argument("--report-json", type=Path, default=None, help="Optional custom JSON report path")
    p_fit_c.add_argument("--report-html", type=Path, default=None, help="Optional custom HTML report path")
    p_fit_c.add_argument("--comparison-csv", type=Path, default=None, help="Optional custom comparison CSV path")
    p_fit_c.add_argument("--comparison-md", type=Path, default=None, help="Optional custom comparison Markdown path")
    p_fit_c.add_argument("--title", default="DeepMix 4-Way Compare Report", help="Interactive report title")
    p_fit_c.add_argument("--seed", type=int, default=0, help="Random seed")
    p_fit_c.add_argument("--epochs", type=int, default=260, help="Training epochs")
    p_fit_c.add_argument("--test-frac", type=float, default=0.2, help="Test fraction")
    p_fit_c.add_argument("--device", default="auto", help='Torch device: "auto", "cuda[:index]", "mps", "cpu"')
    p_fit_c.add_argument(
        "--missing-strategy",
        default="complete_case",
        choices=["complete_case", "median_impute", "median_indicator"],
        help="How to handle missing exposure/confounder values",
    )
    p_fit_c.add_argument("--official-baselines", action="store_true", help="Use official R qgcomp/gWQS backends for baseline comparison")
    p_fit_c.add_argument("--official-rscript-bin", default="Rscript", help="Rscript executable path for official qgcomp/gWQS backends")
    p_fit_c.add_argument("--wqs-official-b", type=int, default=100, help="gWQS bootstrap iterations (official backend)")
    p_fit_c.add_argument("--wqs-official-validation", type=float, default=0.6, help="gWQS validation split fraction in (0,1) (official backend)")
    p_fit_c.add_argument("--wqs-official-rh", type=int, default=1, help="gWQS repeated holdout count (official backend)")
    p_fit_c.add_argument("--official-baseline-fail-fast", action="store_true", help="Fail immediately if official qgcomp/gWQS backend fails")
    p_fit_c.add_argument("--include-shap", action="store_true", help="Enable SHAP explainability")
    p_fit_c.add_argument("--json", action="store_true", help="Print JSON report to stdout")

    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.cmd == "doctor":
        install_status: dict[str, object] | None = None
        r_libs_user = _pick_r_libs_user(args.r_libs_user)
        if bool(args.install_r_baselines):
            install_status = _install_r_baselines(
                rscript_bin=str(args.rscript_bin),
                packages=_OFFICIAL_R_BASELINE_PACKAGES,
                cran_mirror=str(args.cran_mirror),
                r_libs_user=r_libs_user,
            )
            if r_libs_user is None:
                r_libs_user = str(install_status.get("r_libs_user", ""))

        rep = _doctor_report(
            rscript_bin=str(args.rscript_bin),
            r_libs_user=r_libs_user,
            check_r_baselines=True,
            packages=_OFFICIAL_R_BASELINE_PACKAGES,
        )
        if install_status is not None:
            rep["r_baseline_install"] = install_status
        if args.json:
            print(json.dumps(rep, indent=2, sort_keys=True))
            if install_status is not None and not bool(install_status.get("ok", False)):
                return 2
        else:
            py = rep.get("python", {})
            mods = rep.get("modules", {})
            opt = rep.get("optional_modules", {})
            rs = rep.get("rscript", {})
            rb = rep.get("r_baselines", {})
            print(f"Python: {py.get('version')} ({py.get('executable')})")
            print(f"Platform: {py.get('platform')}")
            print()
            print("Core modules:")
            for k in ("numpy", "pandas", "torch"):
                ok = bool(mods.get(k))
                print(f"  - {k}: {'OK' if ok else 'MISSING'}")
            print("Optional modules:")
            for k in ("shap", "scikit_learn", "optuna", "statsmodels", "pyarrow"):
                ok = bool(opt.get(k))
                print(f"  - {k}: {'OK' if ok else 'MISSING'}")
            print(f"Rscript: {'OK' if rs.get('available') else 'MISSING'}")
            print(f"  bin: {rs.get('bin')}")
            if rs.get("detail"):
                print(f"  detail: {rs.get('detail')}")
            print("Official R baselines:")
            if bool(rb.get("checked")):
                for rec in rb.get("packages", []):
                    name = str(rec.get("package", ""))
                    ok = bool(rec.get("installed", False))
                    ver = str(rec.get("version", "")).strip()
                    ver_txt = f" (v{ver})" if ver else ""
                    print(f"  - {name}: {'OK' if ok else 'MISSING'}{ver_txt}")
                rb_user = str(rb.get("r_libs_user", "")).strip()
                if rb_user:
                    print(f"  R_LIBS_USER: {rb_user}")
                libpaths = [str(x) for x in rb.get("libpaths", []) if str(x).strip()]
                if libpaths:
                    print(f"  libpaths[0]: {libpaths[0]}")
                if not bool(rb.get("ok", False)) and install_status is None:
                    print("  hint: python -m deepmix doctor --install-r-baselines --r-libs-user ~/.deepmix_r_lib")
            else:
                print(f"  - check skipped: {rb.get('error', 'n/a')}")
            if install_status is not None:
                print(f"R baseline install: {'OK' if install_status.get('ok') else 'FAILED'}")
                print(f"  target: {install_status.get('r_libs_user')}")
                installed = install_status.get("installed_packages", [])
                if isinstance(installed, list) and len(installed) > 0:
                    print(f"  installed: {', '.join(str(x) for x in installed)}")
                if install_status.get("detail"):
                    print(f"  detail: {install_status.get('detail')}")
                if not bool(install_status.get("ok", False)):
                    return 2
        return 0

    if args.cmd == "eval" and args.eval_cmd == "nhanes-summary":
        from .eval.nhanes_summary import summarize_stage26_run, write_stage26_summary_outputs

        summary = summarize_stage26_run(
            run_dir=(None if args.run_dir is None else Path(args.run_dir)),
            base_dir=Path(args.base_dir),
        )
        outputs = write_stage26_summary_outputs(summary=summary, out_dir=Path(args.out_dir))
        if args.json:
            print(json.dumps(summary, indent=2, sort_keys=True))
        else:
            run_path = summary.get("run_dir", "n/a")
            n_cases = summary.get("n_case_rows", 0)
            n_models = summary.get("n_models", 0)
            win = summary.get("deepmix_win_rate_vs_best_baseline", float("nan"))
            print(f"NHANES summary complete: {run_path}")
            print(f"Case rows: {n_cases} | Models: {n_models}")
            if win == win:
                print(f"DeepMix win-rate vs best baseline: {100.0 * float(win):.2f}%")
            for k, v in outputs.items():
                print(f"{k}: {v}")
        return 0

    if args.cmd == "eval" and args.eval_cmd == "nhanes-missing-sweep":
        from .eval.nhanes_summary import summarize_stage26_missing_sweep, write_stage26_missing_sweep_outputs
        from .report.missing_sweep_dashboard import write_missing_sweep_dashboard

        run_dirs = None
        if args.run_dirs is not None and len(args.run_dirs) > 0:
            run_dirs = [Path(x) for x in args.run_dirs]
        summary = summarize_stage26_missing_sweep(
            run_dirs=run_dirs,
            base_dir=Path(args.base_dir),
        )
        outputs = write_stage26_missing_sweep_outputs(summary=summary, out_dir=Path(args.out_dir))
        dash_out = (
            Path(args.dashboard_html)
            if args.dashboard_html is not None
            else (Path(args.out_dir) / "nhanes_missing_sweep_dashboard.html")
        )
        dash_path = write_missing_sweep_dashboard(
            summary=summary,
            out_path=dash_out,
            title=str(args.dashboard_title),
        )
        outputs["dashboard_html"] = str(dash_path)
        if args.json:
            print(json.dumps(summary, indent=2, sort_keys=True))
        else:
            n_runs = int(summary.get("n_runs", 0))
            print(f"NHANES missing-sweep summary complete: runs={n_runs}")
            rows = summary.get("strategy_case_summary", [])
            if isinstance(rows, list) and rows:
                best = sorted(rows, key=lambda r: (-float(r.get("deepmix_win_rate", float("-inf"))), -float(r.get("delta_mse_mean", float("-inf")))))[0]
                print(
                    f"Best strategy (win-rate): {best.get('missing_strategy')} | "
                    f"win-rate={100.0 * float(best.get('deepmix_win_rate', 0.0)):.2f}%"
                )
            for k, v in outputs.items():
                print(f"{k}: {v}")
        return 0

    if args.cmd == "eval" and args.eval_cmd == "nhanes-core-compare-batch":
        from .eval.nhanes_compare_batch import run_nhanes_core_compare_batch

        summary = run_nhanes_core_compare_batch(
            run_dir=(None if args.run_dir is None else Path(args.run_dir)),
            base_dir=Path(args.base_dir),
            out_dir=Path(args.out_dir),
            dataset_side=str(args.dataset_side),
            scenarios=(None if args.scenarios is None else [str(x) for x in args.scenarios]),
            panels=(None if args.panels is None else [str(x) for x in args.panels]),
            outcomes=(None if args.outcomes is None else [str(x) for x in args.outcomes]),
            missing_strategy=str(args.missing_strategy),
            seed=int(args.seed),
            epochs=int(args.epochs),
            device=str(args.device),
            max_cases=(None if args.max_cases is None else int(args.max_cases)),
            include_shap=bool(args.include_shap),
        )
        if args.json:
            print(json.dumps(summary, indent=2, sort_keys=True))
        else:
            print(
                f"NHANES core compare batch complete: "
                f"run={summary.get('n_cases_run', 0)} skipped={summary.get('n_cases_skipped', 0)} "
                f"(requested={summary.get('n_cases_requested', 0)})"
            )
            wr = summary.get("deepmix_win_rate", float("nan"))
            if wr == wr:
                print(f"DeepMix win-rate: {100.0 * float(wr):.2f}%")
            for k, v in (summary.get("paths", {}) or {}).items():
                print(f"{k}: {v}")
        return 0

    if args.cmd == "eval" and args.eval_cmd == "mixture-benchmark":
        from .eval.mixture_benchmark import run_mixture_benchmark

        summary = run_mixture_benchmark(
            scenarios=[str(x) for x in args.scenarios],
            n_values=[int(x) for x in args.n_values],
            p_values=[int(x) for x in args.p_values],
            rho_values=[float(x) for x in args.rho_values],
            n_replications=int(args.replications),
            k=int(args.k),
            noise_sd=float(args.noise_sd),
            test_frac=float(args.test_frac),
            counteracting_effects=bool(args.counteracting_effects),
            q_bins=int(args.q_bins),
            qgcomp_backend=str(args.qgcomp_backend),
            qgcomp_rscript_bin=str(args.qgcomp_rscript_bin),
            wqs_backend=str(args.wqs_backend),
            wqs_official_b=int(args.wqs_official_b),
            wqs_official_validation=float(args.wqs_official_validation),
            wqs_official_rh=int(args.wqs_official_rh),
            wqs_rscript_bin=str(args.wqs_rscript_bin),
            deepmix_arch=str(args.deepmix_arch),
            deepmix_epochs=int(args.deepmix_epochs),
            deepmix_hidden_dim=int(args.deepmix_hidden_dim),
            deepmix_lr=float(args.deepmix_lr),
            deepmix_batch_size=int(args.deepmix_batch_size),
            deepmix_weight_decay=float(args.deepmix_weight_decay),
            deepmix_patience=int(args.deepmix_patience),
            deepmix_min_delta=float(args.deepmix_min_delta),
            deepmix_device=str(args.deepmix_device),
            include_elastic_net=bool(args.include_elastic_net),
            include_super_learner=bool(args.include_super_learner),
            super_learner_folds=int(args.super_learner_folds),
            super_learner_alpha=float(args.super_learner_alpha),
            include_bkmr=bool(args.include_bkmr),
            bkmr_iter=int(args.bkmr_iter),
            bkmr_train_max_n=int(args.bkmr_train_max_n),
            bkmr_sel_start=(None if args.bkmr_sel_start is None else int(args.bkmr_sel_start)),
            bkmr_sel_step=int(args.bkmr_sel_step),
            bkmr_rscript_bin=str(args.bkmr_rscript_bin),
            include_bart=bool(args.include_bart),
            bart_n_trees=int(args.bart_n_trees),
            bart_n_skip=int(args.bart_n_skip),
            bart_n_post=int(args.bart_n_post),
            bart_keep_every=int(args.bart_keep_every),
            bart_rscript_bin=str(args.bart_rscript_bin),
            optional_baseline_fail_fast=bool(args.optional_baseline_fail_fast),
            out=Path(args.out),
            verbose=not bool(args.json),
        )
        if args.json:
            print(json.dumps(summary, indent=2, sort_keys=True))
        else:
            print("Unified mixture benchmark complete.")
            print(f"runs: {len(summary.get('per_run', []))} | total_runtime_sec={summary.get('total_runtime_sec', 0.0):.3f}")
            print(f"report: {args.out}")
            opt_err = summary.get("optional_method_errors", {})
            if isinstance(opt_err, dict) and opt_err:
                print(f"optional baseline errors: {opt_err}")
            agg = summary.get("aggregated", [])
            if isinstance(agg, list) and agg:
                first = agg[0]
                models = first.get("models", {})
                if "deepmix" in models:
                    dm = models["deepmix"]
                    print(
                        "first-cell deepmix: "
                        f"mse={float(dm.get('prediction_mse_mean', float('nan'))):.6f} "
                        f"sel_sens={float(dm.get('selection_sensitivity_mean', float('nan'))):.3f} "
                        f"joint_cov={float(dm.get('joint_ci95_coverage_mean', float('nan'))):.3f}"
                    )
        return 0

    if args.cmd == "eval" and args.eval_cmd == "full-benchmark-profile":
        from .eval.full_benchmark_profile import run_full_benchmark_profile

        summary = run_full_benchmark_profile(
            out_dir=Path(args.out_dir),
            seed=int(args.seed),
            deepmix_device=str(args.deepmix_device),
            run_unified_sim=not bool(args.no_unified_sim),
            run_type1=not bool(args.no_type1),
            run_scalability=not bool(args.no_scalability),
            run_nhanes_core=bool(args.run_nhanes_core),
            niehs_cases_json=(None if args.niehs_cases_json is None else Path(args.niehs_cases_json)),
            unified_replications=int(args.unified_replications),
            unified_scenarios=[str(x) for x in args.unified_scenarios],
            unified_n_values=[int(x) for x in args.unified_n_values],
            unified_p_values=[int(x) for x in args.unified_p_values],
            unified_rho_values=[float(x) for x in args.unified_rho_values],
            unified_k=int(args.unified_k),
            unified_noise_sd=float(args.unified_noise_sd),
            unified_test_frac=float(args.unified_test_frac),
            unified_deepmix_arch=str(args.unified_deepmix_arch),
            unified_deepmix_epochs=int(args.unified_deepmix_epochs),
            unified_deepmix_hidden_dim=int(args.unified_deepmix_hidden_dim),
            unified_deepmix_patience=int(args.unified_deepmix_patience),
            unified_deepmix_min_delta=float(args.unified_deepmix_min_delta),
            unified_verbose=bool(args.unified_verbose),
            include_bkmr=bool(args.include_bkmr),
            bkmr_iter=int(args.bkmr_iter),
            bkmr_train_max_n=int(args.bkmr_train_max_n),
            include_bart=bool(args.include_bart),
            include_elastic_net=bool(args.include_elastic_net),
            include_super_learner=bool(args.include_super_learner),
            type1_replications=int(args.type1_replications),
            scalability_seeds=int(args.scalability_seeds),
            qgcomp_backend=str(args.qgcomp_backend),
            qgcomp_rscript_bin=str(args.qgcomp_rscript_bin),
            wqs_backend=str(args.wqs_backend),
            wqs_official_b=int(args.wqs_official_b),
            wqs_official_validation=float(args.wqs_official_validation),
            wqs_official_rh=int(args.wqs_official_rh),
            wqs_rscript_bin=str(args.wqs_rscript_bin),
            nhanes_run_dir=(None if args.nhanes_run_dir is None else Path(args.nhanes_run_dir)),
            nhanes_base_dir=Path(args.nhanes_base_dir),
        )
        if args.json:
            print(json.dumps(summary, indent=2, sort_keys=True))
        else:
            print("Full benchmark profile complete.")
            print(f"out_dir: {summary.get('out_dir')}")
            for sec, rec in (summary.get("sections", {}) or {}).items():
                enabled = bool(rec.get("enabled", False))
                print(f"{sec}: {'ON' if enabled else 'OFF'}")
            paths = summary.get("paths", {})
            if isinstance(paths, dict):
                for k, v in paths.items():
                    print(f"{k}: {v}")
        return 0

    if args.cmd == "data" and args.data_cmd == "nhanes" and args.nhanes_cmd == "url":
        print(nhanes_xpt_url(cycle=args.cycle, file=args.file))
        return 0

    if args.cmd == "data" and args.data_cmd == "nhanes" and args.nhanes_cmd == "download":
        spec = NhanesDownloadSpec(cycle=args.cycle, file=args.file)
        out = spec.download(data_dir=args.data_dir, force=args.force)
        print(str(out))
        return 0

    if args.cmd == "data" and args.data_cmd == "nhanes" and args.nhanes_cmd == "download-manifest":
        outputs = download_nhanes_manifest(
            manifest_path=args.manifest,
            data_dir=args.data_dir,
            force=args.force,
        )
        for p in outputs:
            print(str(p))
        return 0

    if args.cmd == "data" and args.data_cmd == "nhanes" and args.nhanes_cmd == "list-files":
        rows = list_nhanes_component_files(component=args.component, cycle=args.cycle, query=args.query)
        if args.json:
            print(json.dumps(rows, indent=2, sort_keys=True))
        else:
            for r in rows:
                print(f"{r['file']}\t{r.get('title','')}\t{r['data_url']}\t{r['doc_url']}")
        return 0

    if args.cmd == "data" and args.data_cmd == "nhanes" and args.nhanes_cmd == "columns":
        from .data.nhanes_tabular import nhanes_columns

        cols = nhanes_columns(cycle=args.cycle, file=args.file, data_dir=args.data_dir, force_download=args.force)
        if args.json:
            print(json.dumps(cols, indent=2))
        else:
            for c in cols:
                print(c)
        return 0

    if args.cmd == "data" and args.data_cmd == "nhanes" and args.nhanes_cmd == "merge":
        from .data.nhanes_tabular import merge_nhanes_tables, write_table

        df = merge_nhanes_tables(
            cycle=args.cycle,
            files=[str(f) for f in args.files],
            data_dir=args.data_dir,
            how=args.how,
            prefix_columns=bool(args.prefix),
            force_download=bool(args.force),
        )
        write_table(df, args.out)
        if args.json:
            meta = {
                "cycle": args.cycle,
                "files": [str(f) for f in args.files],
                "how": args.how,
                "prefix": bool(args.prefix),
                "rows": int(df.shape[0]),
                "cols": int(df.shape[1]),
                "out": str(args.out),
            }
            print(json.dumps(meta, indent=2, sort_keys=True))
        else:
            print(f"{df.shape[0]}\t{df.shape[1]}")
            print(str(args.out))
        return 0

    if args.cmd == "report" and args.report_cmd == "interactive":
        from .report.interactive import write_interactive_report_from_json

        out = write_interactive_report_from_json(
            report_path=args.input,
            out_path=args.out,
            title=(None if args.title is None else str(args.title)),
        )
        print(str(out))
        return 0

    if args.cmd == "poc" and args.poc_cmd == "s1":
        # Lazy import so data-only usage doesn't require torch installed.
        from .poc.s1 import run_poc_s1

        report = run_poc_s1(
            n=args.n,
            p=args.p,
            k=args.k,
            seed=args.seed,
            rho=args.rho,
            noise_sd=args.noise_sd,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            q=args.q,
            device=args.device,
            out_path=args.out,
        )
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            # Human-readable summary.
            print(f"DeepMix test MSE: {report['metrics']['deepmix']['mse_test']:.6f}")
            print(f"OLS test MSE:     {report['metrics']['ols']['mse_test']:.6f}")
            print(f"qg-comp test MSE: {report['metrics']['qgcomp']['mse_test']:.6f}")
            print()
            print("Top weights (true vs deepmix vs qg-comp):")
            rows = report["weights"]["rows"]
            for r in rows[: min(10, len(rows))]:
                print(
                    f"{r['exposure']}\ttrue={r['true']:+.4f}\tdeepmix={r['deepmix_grad']:+.4f}\tqgcomp={r['qgcomp']:+.4f}"
                )
            if args.out:
                print()
                print(f"Wrote report: {args.out}")
        return 0

    if args.cmd == "poc" and args.poc_cmd == "s3":
        from .poc.s3 import run_poc_s3

        report = run_poc_s3(
            n=args.n,
            p=args.p,
            k=args.k,
            seed=args.seed,
            rho=args.rho,
            noise_sd=args.noise_sd,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            q=args.q,
            device=args.device,
            out_path=args.out,
        )
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(f"DeepMix test MSE: {report['metrics']['deepmix']['mse_test']:.6f}")
            print(f"OLS test MSE:     {report['metrics']['ols']['mse_test']:.6f}")
            print(f"qg-comp test MSE: {report['metrics']['qgcomp']['mse_test']:.6f}")
            if args.out:
                print()
                print(f"Wrote report: {args.out}")
        return 0

    if args.cmd == "poc" and args.poc_cmd == "s4":
        from .poc.s4 import run_poc_s4

        report = run_poc_s4(
            n=args.n,
            p=args.p,
            k=args.k,
            seed=args.seed,
            rho=args.rho,
            noise_sd=args.noise_sd,
            n_interactions=args.n_interactions,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            q=args.q,
            device=args.device,
            out_path=args.out,
        )
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(f"DeepMix (add) test MSE: {report['metrics']['deepmix_additive']['mse_test']:.6f}")
            print(f"DeepMix (int) test MSE: {report['metrics']['deepmix_interaction']['mse_test']:.6f}")
            print(f"OLS test MSE:           {report['metrics']['ols']['mse_test']:.6f}")
            print(f"qg-comp test MSE:       {report['metrics']['qgcomp']['mse_test']:.6f}")
            print()
            print(f"True interaction pairs: {report['truth']['interaction_pairs']}")
            tops = report["interactions"]["top_attention_pairs"]
            if tops:
                print("Top attention pairs:")
                for r in tops[: min(10, len(tops))]:
                    pair = r["pair"]
                    w = r["weight"]
                    print(f"{pair[0]}:{pair[1]}\t{w:.6f}")
            if args.out:
                print()
                print(f"Wrote report: {args.out}")
        return 0

    if args.cmd == "fit" and args.fit_cmd == "beginner":
        from .fit.gaussian import fit_gaussian_tabular
        from .report.interactive import write_interactive_report

        report_json_path, report_html_path = _beginner_report_paths(
            out_dir=Path(args.out_dir),
            report_json=args.report_json,
            report_html=args.report_html,
        )

        p = len(args.exposures)
        report = fit_gaussian_tabular(
            data_path=args.data,
            outcome=str(args.outcome),
            exposures=[str(x) for x in args.exposures],
            confounders=[str(x) for x in args.confounders] if args.confounders else [],
            interactions=True,
            standardize=True,
            dropna=True,
            test_frac=float(args.test_frac),
            seed=int(args.seed),
            epochs=int(args.epochs),
            lr=8e-4,
            batch_size=512,
            weight_decay=1e-6,
            hidden_dim=96,
            model_arch="emt",
            tf_n_heads=4,
            tf_n_layers=2,
            tf_ff_mult=2.0,
            tf_dropout=0.1,
            emt_drop_path_rate=0.05,
            emt_layer_scale_init=0.15,
            deepmix_ema_decay=0.997,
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
            emt_pairwise_topk=min(24, max(8, int(p * 2))),
            emt_pairwise_symmetric_forward=True,
            emt_pairwise_symmetry=0.0005,
            emt_token_dropout=0.05,
            emt_gate_entropy=0.0002,
            emt_component_balance=0.0005,
            emt_component_balance_target=0.6,
            q=4,
            wqs_direction="auto",
            qgcomp_backend=("official_r" if bool(args.official_baselines) else "simplified"),
            qgcomp_rscript_bin=str(args.official_rscript_bin),
            wqs_backend=("official_r" if bool(args.official_baselines) else "simplified"),
            wqs_rscript_bin=str(args.official_rscript_bin),
            wqs_official_b=int(args.wqs_official_b),
            wqs_official_validation=float(args.wqs_official_validation),
            wqs_official_rh=int(args.wqs_official_rh),
            official_baseline_fail_fast=bool(args.official_baseline_fail_fast),
            device=str(args.device),
            deepmix_linear_head=True,
            val_frac=0.15,
            early_stopping_patience=30,
            early_stopping_min_delta=0.0,
            exposure_winsorize_tail=0.01,
            exposure_log1p=True,
            missing_strategy=str(args.missing_strategy),
            include_ml_baselines=False,
            include_shap=(not bool(args.skip_shap)),
            deepmix_shap_method="auto",
            shap_max_samples=220,
            shap_background_samples=90,
            shap_kernel_nsamples=180,
            importance_permutation=False,
            importance_permutation_repeats=120,
            importance_alpha=0.05,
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
            out_path=report_json_path,
        )
        write_interactive_report(
            report=report,
            out_path=report_html_path,
            title=str(args.title),
        )
        cmp_outputs = _write_core4_comparison_artifacts(
            report=report,
            out_dir=Path(args.out_dir),
            prefix="core4_comparison",
        )
        cmp_rows = _core4_comparison_rows(report)

        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            m = report.get("metrics", {})
            dm = m.get("deepmix", {})
            qg = m.get("qgcomp", {})
            wqs = m.get("wqs", {})
            ols = m.get("ols", {})
            print("DeepMix beginner run complete.")
            if dm:
                print(f"DeepMix test MSE: {dm.get('mse_test', float('nan')):.6f}")
            if qg:
                print(
                    "qg-comp test MSE: "
                    f"{qg.get('mse_test', float('nan')):.6f} "
                    f"(backend={qg.get('backend', 'simplified')})"
                )
            if wqs:
                print(
                    "WQS test MSE:     "
                    f"{wqs.get('mse_test', float('nan')):.6f} "
                    f"(backend={wqs.get('backend', 'simplified')})"
                )
            if ols:
                print(f"OLS test MSE:     {ols.get('mse_test', float('nan')):.6f}")
            rows = report.get("weights", {}).get("rows", [])
            if rows:
                key = sorted(
                    rows,
                    key=lambda r: -float(
                        100.0
                        * float(r.get("deepmix_shap_absnorm", r.get("deepmix_absnorm", 0.0)))
                    ),
                )[0]
                share = 100.0 * float(key.get("deepmix_shap_absnorm", key.get("deepmix_absnorm", 0.0)))
                print(f"Top exposure: {key.get('exposure')} ({share:.2f}%)")
            print()
            print("Core 4-way ranking:")
            for r in cmp_rows:
                print(
                    f"{r['rank']}. {str(r['model']).upper():<7} "
                    f"MSE={float(r['mse_test']):.6f} "
                    f"(delta_vs_best={float(r['delta_vs_best']):.6f})"
                )
            print(f"JSON report: {report_json_path}")
            print(f"Interactive HTML: {report_html_path}")
            print(f"Comparison CSV: {cmp_outputs['comparison_csv']}")
            print(f"Comparison MD:  {cmp_outputs['comparison_md']}")
        return 0

    if args.cmd == "fit" and args.fit_cmd == "compare":
        import pandas as pd

        from .fit.gaussian import fit_gaussian_tabular
        from .report.interactive import write_interactive_report

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        report_json_path = Path(args.report_json) if args.report_json is not None else (out_dir / "compare_report.json")
        report_html_path = Path(args.report_html) if args.report_html is not None else (out_dir / "compare_report.html")
        comparison_csv_path = Path(args.comparison_csv) if args.comparison_csv is not None else (out_dir / "core4_comparison.csv")
        comparison_md_path = Path(args.comparison_md) if args.comparison_md is not None else (out_dir / "core4_comparison.md")
        report_json_path.parent.mkdir(parents=True, exist_ok=True)
        report_html_path.parent.mkdir(parents=True, exist_ok=True)
        comparison_csv_path.parent.mkdir(parents=True, exist_ok=True)
        comparison_md_path.parent.mkdir(parents=True, exist_ok=True)

        p = len(args.exposures)
        report = fit_gaussian_tabular(
            data_path=args.data,
            outcome=str(args.outcome),
            exposures=[str(x) for x in args.exposures],
            confounders=[str(x) for x in args.confounders] if args.confounders else [],
            interactions=True,
            standardize=True,
            dropna=True,
            test_frac=float(args.test_frac),
            seed=int(args.seed),
            epochs=int(args.epochs),
            lr=8e-4,
            batch_size=512,
            weight_decay=1e-6,
            hidden_dim=96,
            model_arch="emt",
            tf_n_heads=4,
            tf_n_layers=2,
            tf_ff_mult=2.0,
            tf_dropout=0.1,
            emt_drop_path_rate=0.05,
            emt_layer_scale_init=0.15,
            deepmix_ema_decay=0.997,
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
            emt_pairwise_topk=min(24, max(8, int(p * 2))),
            emt_pairwise_symmetric_forward=True,
            emt_pairwise_symmetry=0.0005,
            emt_token_dropout=0.05,
            emt_gate_entropy=0.0002,
            emt_component_balance=0.0005,
            emt_component_balance_target=0.6,
            q=4,
            wqs_direction="auto",
            qgcomp_backend=("official_r" if bool(args.official_baselines) else "simplified"),
            qgcomp_rscript_bin=str(args.official_rscript_bin),
            wqs_backend=("official_r" if bool(args.official_baselines) else "simplified"),
            wqs_rscript_bin=str(args.official_rscript_bin),
            wqs_official_b=int(args.wqs_official_b),
            wqs_official_validation=float(args.wqs_official_validation),
            wqs_official_rh=int(args.wqs_official_rh),
            official_baseline_fail_fast=bool(args.official_baseline_fail_fast),
            device=str(args.device),
            deepmix_linear_head=True,
            val_frac=0.15,
            early_stopping_patience=30,
            early_stopping_min_delta=0.0,
            exposure_winsorize_tail=0.01,
            exposure_log1p=True,
            missing_strategy=str(args.missing_strategy),
            include_ml_baselines=False,
            include_shap=bool(args.include_shap),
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
            out_path=report_json_path,
        )
        write_interactive_report(
            report=report,
            out_path=report_html_path,
            title=str(args.title),
        )
        cmp_rows = _core4_comparison_rows(report)
        pd.DataFrame(cmp_rows).to_csv(comparison_csv_path, index=False)
        comparison_md_path.write_text(_core4_comparison_markdown(cmp_rows), encoding="utf-8")

        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print("4-way comparison complete (OLS / qgcomp / WQS / DeepMix).")
            print(
                f"qgcomp backend={report['metrics']['qgcomp'].get('backend', 'simplified')} | "
                f"WQS backend={report['metrics']['wqs'].get('backend', 'simplified')}"
            )
            for r in cmp_rows:
                print(
                    f"{r['rank']}. {str(r['model']).upper():<7} "
                    f"MSE={float(r['mse_test']):.6f} "
                    f"(delta_vs_best={float(r['delta_vs_best']):.6f})"
                )
            print(f"JSON report:      {report_json_path}")
            print(f"Interactive HTML: {report_html_path}")
            print(f"Comparison CSV:   {comparison_csv_path}")
            print(f"Comparison MD:    {comparison_md_path}")
        return 0

    if args.cmd == "fit" and args.fit_cmd == "gaussian":
        from .fit.gaussian import fit_gaussian_tabular

        _apply_gaussian_preset(args)

        report = fit_gaussian_tabular(
            data_path=args.data,
            outcome=args.outcome,
            exposures=[str(x) for x in args.exposures],
            confounders=[str(x) for x in args.confounders] if args.confounders else [],
            interactions=bool(args.interactions),
            standardize=not bool(args.no_standardize),
            dropna=not bool(args.no_dropna),
            test_frac=float(args.test_frac),
            seed=int(args.seed),
            epochs=int(args.epochs),
            lr=float(args.lr),
            batch_size=int(args.batch_size),
            weight_decay=float(args.weight_decay),
            hidden_dim=int(args.hidden_dim),
            model_arch=str(args.model_arch),
            exposure_dropout=float(args.exposure_dropout),
            mc_dropout_samples=int(args.mc_dropout_samples),
            tf_n_heads=int(args.tf_heads),
            tf_n_layers=int(args.tf_layers),
            tf_ff_mult=float(args.tf_ff_mult),
            tf_dropout=float(args.tf_dropout),
            emt_drop_path_rate=float(args.emt_drop_path_rate),
            emt_layer_scale_init=float(args.emt_layer_scale_init),
            deepmix_ema_decay=float(args.deepmix_ema_decay),
            deepmix_ensemble_members=int(args.deepmix_ensemble_members),
            deepmix_ensemble_seed_step=int(args.deepmix_ensemble_seed_step),
            deepmix_model_soup=bool(args.deepmix_model_soup),
            stacking_enable=bool(args.stacking_enable),
            stacking_folds=int(args.stacking_folds),
            stacking_meta_alpha=float(args.stacking_meta_alpha),
            stacking_deepmix_epochs=(
                None if args.stacking_deepmix_epochs is None else int(args.stacking_deepmix_epochs)
            ),
            stacking_include_deepmix=not bool(args.stacking_no_deepmix),
            entity_id_col=(None if args.entity_id_col is None else str(args.entity_id_col)),
            strict_no_leakage=bool(args.strict_no_leakage),
            external_pretrain_paths=(
                None if args.external_pretrain_paths is None else [Path(p) for p in args.external_pretrain_paths]
            ),
            external_pretrain_val_frac=float(args.external_pretrain_val_frac),
            emt_quantile_bins=int(args.emt_quantile_bins),
            emt_use_vsn=bool(args.emt_use_vsn),
            emt_vsn_hidden=int(args.emt_vsn_hidden),
            emt_attention_l1=float(args.emt_attention_l1),
            emt_gate_l1=float(args.emt_gate_l1),
            emt_monotonicity=float(args.emt_monotonicity),
            emt_monotonicity_delta=float(args.emt_monotonicity_delta),
            emt_use_cnn_stem=bool(args.emt_use_cnn_stem),
            emt_cnn_kernel_size=int(args.emt_cnn_kernel_size),
            emt_use_cross_attention=bool(args.emt_use_cross_attention),
            chemical_descriptor_path=(None if args.chemical_descriptor_csv is None else args.chemical_descriptor_csv),
            descriptor_id_col=str(args.descriptor_id_col),
            descriptor_cols=(None if args.descriptor_cols is None else [str(c) for c in args.descriptor_cols]),
            q=int(args.q),
            wqs_direction=str(args.wqs_direction),
            qgcomp_backend=str(args.qgcomp_backend),
            qgcomp_rscript_bin=str(args.qgcomp_rscript_bin),
            wqs_backend=str(args.wqs_backend),
            wqs_rscript_bin=str(args.wqs_rscript_bin),
            wqs_official_b=int(args.wqs_official_b),
            wqs_official_validation=float(args.wqs_official_validation),
            wqs_official_rh=int(args.wqs_official_rh),
            official_baseline_fail_fast=bool(args.official_baseline_fail_fast),
            device=str(args.device),
            tune_optuna=bool(args.optuna),
            optuna_trials=int(args.optuna_trials),
            optuna_cv_folds=int(args.optuna_cv_folds),
            optuna_timeout_sec=(None if args.optuna_timeout_sec is None else float(args.optuna_timeout_sec)),
            optuna_epochs=(None if args.optuna_epochs is None else int(args.optuna_epochs)),
            optuna_weighted_metric=bool(args.optuna_weighted_metric),
            deepmix_linear_head=not bool(args.no_linear_head),
            val_frac=float(args.val_frac),
            early_stopping_patience=int(args.early_stopping_patience),
            early_stopping_min_delta=float(args.early_stopping_min_delta),
            sample_weight_col=(None if args.sample_weight_col is None else str(args.sample_weight_col)),
            sample_weight_clip_tail=float(args.sample_weight_clip_tail),
            exposure_winsorize_tail=float(args.exposure_winsorize_tail),
            exposure_log1p=bool(args.exposure_log1p),
            missing_strategy=str(args.missing_strategy),
            include_ml_baselines=bool(args.ml_baselines),
            rf_n_estimators=int(args.rf_n_estimators),
            rf_max_depth=(None if args.rf_max_depth is None else int(args.rf_max_depth)),
            rf_min_samples_leaf=int(args.rf_min_samples_leaf),
            rf_perm_repeats=int(args.rf_perm_repeats),
            include_shap=bool(args.include_shap),
            shap_max_samples=int(args.shap_max_samples),
            shap_background_samples=int(args.shap_background_samples),
            shap_kernel_nsamples=int(args.shap_kernel_nsamples),
            deepmix_shap_method=str(args.deepmix_shap_method),
            importance_permutation=bool(args.importance_permutation),
            importance_permutation_repeats=int(args.importance_permutation_repeats),
            importance_alpha=float(args.importance_alpha),
            dose_response=bool(args.dose_response),
            dose_response_grid=int(args.dose_response_grid),
            interaction_surface=bool(args.interaction_surface),
            interaction_surface_grid=int(args.interaction_surface_grid),
            interaction_surface_topk=int(args.interaction_surface_topk),
            bkmr_baseline=bool(args.bkmr_baseline),
            bkmr_iter=int(args.bkmr_iter),
            bkmr_train_max_n=int(args.bkmr_train_max_n),
            bkmr_sel_start=(None if args.bkmr_sel_start is None else int(args.bkmr_sel_start)),
            bkmr_sel_step=int(args.bkmr_sel_step),
            bkmr_rscript_bin=str(args.bkmr_rscript_bin),
            bqmr_proxy=bool(args.bqmr_proxy),
            bqmr_quantile=float(args.bqmr_quantile),
            bqmr_bayes=bool(args.bqmr_bayes),
            bqmr_bayes_ndraw=int(args.bqmr_bayes_ndraw),
            bqmr_bayes_keep=int(args.bqmr_bayes_keep),
            bqmr_bayes_rscript_bin=str(args.bqmr_bayes_rscript_bin),
            missing_robustness=bool(args.missing_robustness),
            missing_rates=[float(x) for x in args.missing_rates],
            missing_repeats=int(args.missing_repeats),
            noise_robustness=bool(args.noise_robustness),
            noise_sigmas=[float(x) for x in args.noise_sigmas],
            noise_repeats=int(args.noise_repeats),
            fairness_eval=bool(args.fairness_eval),
            fairness_sensitive_cols=(None if args.fairness_sensitive_cols is None else [str(c) for c in args.fairness_sensitive_cols]),
            fairness_label_quantile=float(args.fairness_label_quantile),
            fairness_positive_above=not bool(args.fairness_positive_below),
            fairness_min_group_n=int(args.fairness_min_group_n),
            fairness_mitigation=str(args.fairness_mitigation),
            fairness_mitigation_models=(
                None
                if args.fairness_mitigation_models is None
                else [str(c) for c in args.fairness_mitigation_models]
            ),
            fairness_mitigation_grid_size=int(args.fairness_mitigation_grid_size),
            fairness_mitigation_max_iters=int(args.fairness_mitigation_max_iters),
            fairness_mitigation_error_weight=float(args.fairness_mitigation_error_weight),
            fairness_mitigation_dpd_weight=float(args.fairness_mitigation_dpd_weight),
            fairness_mitigation_eod_weight=float(args.fairness_mitigation_eod_weight),
            pretrain_epochs=int(args.pretrain_epochs),
            pretrain_lr=(None if args.pretrain_lr is None else float(args.pretrain_lr)),
            pretrain_weight_decay=(None if args.pretrain_weight_decay is None else float(args.pretrain_weight_decay)),
            pretrain_mode=str(args.pretrain_mode),
            pretrain_probe_epochs=int(args.pretrain_probe_epochs),
            pretrain_probe_lr=(None if args.pretrain_probe_lr is None else float(args.pretrain_probe_lr)),
            finetune_train_max_n=(None if args.finetune_train_max_n is None else int(args.finetune_train_max_n)),
            causal_dr=not bool(args.no_causal_dr),
            causal_delta=float(args.causal_delta),
            causal_ratio_clip=float(args.causal_ratio_clip),
            out_path=args.out,
        )
        interactive_report_path: Path | None = None
        if args.interactive_report_out is not None:
            from .report.interactive import write_interactive_report

            interactive_report_path = write_interactive_report(
                report=report,
                out_path=Path(args.interactive_report_out),
                title=(None if args.report_title is None else str(args.report_title)),
            )
        cmp_rows = _core4_comparison_rows(report)
        cmp_outputs: dict[str, str] = {}
        cmp_out_dir = (
            Path(args.comparison_out_dir)
            if args.comparison_out_dir is not None
            else (Path(args.out).parent if args.out is not None else None)
        )
        if cmp_out_dir is not None:
            cmp_outputs = _write_core4_comparison_artifacts(
                report=report,
                out_dir=cmp_out_dir,
                prefix="core4_comparison",
            )

        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            m = report["metrics"]
            spec = report.get("spec", {})
            print(f"DeepMix test MSE: {m['deepmix']['mse_test']:.6f}  (train {m['deepmix']['train_time_sec']}s)")
            print(f"OLS test MSE:     {m['ols']['mse_test']:.6f}  (train {m['ols']['train_time_sec']}s)")
            print(
                f"qg-comp test MSE: {m['qgcomp']['mse_test']:.6f}  "
                f"(train {m['qgcomp']['train_time_sec']}s; backend={m['qgcomp'].get('backend', 'simplified')})"
            )
            print(
                f"WQS test MSE:     {m['wqs']['mse_test']:.6f}  "
                f"(train {m['wqs']['train_time_sec']}s; dir={m['wqs']['direction']}; "
                f"backend={m['wqs'].get('backend', 'simplified')})"
            )
            if "bkmr" in m:
                print(f"BKMR test MSE:    {m['bkmr']['mse_test']:.6f}  (train {m['bkmr']['train_time_sec']}s)")
            if "bqmr_proxy" in m:
                print(f"BQMR* test MSE:   {m['bqmr_proxy']['mse_test']:.6f}  (train {m['bqmr_proxy']['train_time_sec']}s)")
            if "bqmr_bayes" in m:
                print(f"BQMR(Bayes) MSE:  {m['bqmr_bayes']['mse_test']:.6f}  (train {m['bqmr_bayes']['train_time_sec']}s)")
            if "model_arch" in spec:
                print(f"DeepMix architecture: {spec['model_arch']}")
                print(
                    f"Fit preset: {str(getattr(args, 'fit_preset', 'none'))} | "
                    f"auto_hd={bool(getattr(args, 'auto_hd', False))}"
                )
            if "missing_strategy" in spec:
                print(f"Missing strategy: {spec['missing_strategy']}")
            if "random_forest" in m:
                print(f"RF test MSE:      {m['random_forest']['mse_test']:.6f}  (train {m['random_forest']['train_time_sec']}s)")
            if "hist_gbm" in m:
                print(f"HistGBM test MSE: {m['hist_gbm']['mse_test']:.6f}  (train {m['hist_gbm']['train_time_sec']}s)")
            if "mse_test_weighted" in m["deepmix"]:
                print(
                    f"DeepMix weighted MSE: {m['deepmix']['mse_test_weighted']:.6f} | "
                    f"OLS: {m['ols']['mse_test_weighted']:.6f} | "
                    f"qg-comp: {m['qgcomp']['mse_test_weighted']:.6f} | "
                    f"WQS: {m['wqs']['mse_test_weighted']:.6f}"
                )
                if (
                    "random_forest" in m
                    and "hist_gbm" in m
                    and "mse_test_weighted" in m["random_forest"]
                    and "mse_test_weighted" in m["hist_gbm"]
                ):
                    print(
                        f"RF weighted MSE: {m['random_forest']['mse_test_weighted']:.6f} | "
                        f"HistGBM: {m['hist_gbm']['mse_test_weighted']:.6f}"
                    )
                if "bkmr" in m and "mse_test_weighted" in m["bkmr"]:
                    print(f"BKMR weighted MSE: {m['bkmr']['mse_test_weighted']:.6f}")
                if "bqmr_proxy" in m and "mse_test_weighted" in m["bqmr_proxy"]:
                    print(f"BQMR* weighted MSE: {m['bqmr_proxy']['mse_test_weighted']:.6f}")
                if "bqmr_bayes" in m and "mse_test_weighted" in m["bqmr_bayes"]:
                    print(f"BQMR(Bayes) weighted MSE: {m['bqmr_bayes']['mse_test_weighted']:.6f}")
            tune = report.get("tuning", {})
            if tune.get("enabled"):
                print()
                print(
                    f"Optuna best CV MSE: {tune['best_value']:.6f} "
                    f"(trials={tune['n_trials']}, folds={tune['cv_folds']}, time={tune['tuning_time_sec']}s)"
                )
                bp = tune.get("best_params", {})
                if bp:
                    print(
                        "Selected params: "
                        f"hidden_dim={bp.get('hidden_dim')} lr={bp.get('lr')} "
                        f"batch_size={bp.get('batch_size')} weight_decay={bp.get('weight_decay')}"
                    )
            pre = report.get("deepmix_train", {}).get("pretraining", {})
            if pre.get("enabled"):
                print()
                print(
                    f"Pretrain->Finetune: pre_n={pre['train_pool_n']} fine_n={pre['finetune_pool_n']} "
                    f"pre_best_ep={pre['best_epoch']} pre_time={pre['train_time_sec']}s"
                )
            probe = report.get("deepmix_train", {}).get("probe_first", {})
            if probe.get("enabled"):
                print(
                    f"Probe-first stage: best_ep={probe['best_epoch']} "
                    f"time={probe['train_time_sec']}s lr={probe['lr']}"
                )
            u = report.get("uncertainty", {})
            if u.get("enabled"):
                print()
                print(
                    f"Uncertainty (MC dropout): std_mean={u['pred_std_mean']:.4f}, "
                    f"CI95 coverage={u['ci95_coverage']:.4f}, width={u['ci95_avg_width']:.4f}"
                )
            xai = report.get("explainability", {}).get("deepmix_shap", {})
            if xai.get("enabled"):
                rows = xai.get("exposure_mean_abs", [])
                if rows:
                    print()
                    print(
                        f"DeepMix SHAP ({xai.get('method')}) top exposures "
                        f"(n_eval={xai.get('n_eval')}, n_bg={xai.get('n_background')}):"
                    )
                    for r in rows[: min(5, len(rows))]:
                        print(
                            f"{r['exposure']}\tmean|SHAP|={r['mean_abs_shap']:.6f}\tshare={r['share_pct']:.2f}%"
                        )
            elif args.include_shap and xai.get("error"):
                print()
                print(f"DeepMix SHAP skipped: {xai['error']}")
            perm_imp = report.get("explainability", {}).get("deepmix_permutation_importance", {})
            if perm_imp.get("enabled"):
                rows = perm_imp.get("rows", [])
                n_sel = int(sum(1 for r in rows if bool(r.get("selected_bh_fdr"))))
                print()
                print(
                    f"Permutation importance: repeats={perm_imp.get('repeats')} "
                    f"alpha={perm_imp.get('alpha')} BH-selected={n_sel}/{len(rows)}"
                )
            if "causal_shift" in report and report["causal_shift"].get("type") == "one_step_dr_shift":
                c = report["causal_shift"]
                print()
                print(
                    f"Causal shift (delta={c['delta']}): DR effect={c['dr_effect']:.6f} "
                    f"[95% CI {c['dr_effect_ci95'][0]:.6f}, {c['dr_effect_ci95'][1]:.6f}]"
                )
            if report["interactions"]["top_attention_pairs"]:
                print()
                print("Top attention pairs:")
                for r in report["interactions"]["top_attention_pairs"][:10]:
                    pair = r["pair"]
                    w = r["weight"]
                    if "share_pct" in r:
                        print(f"{pair[0]}:{pair[1]}\t{w:.6f}\tshare={r['share_pct']:.2f}%")
                    else:
                        print(f"{pair[0]}:{pair[1]}\t{w:.6f}")
            if report["interactions"].get("surfaces"):
                print()
                print(f"Interaction surfaces exported: {len(report['interactions']['surfaces'])}")
            dr = report.get("dose_response", {})
            if dr.get("enabled"):
                print()
                print(f"Dose-response curves exported: {len(dr.get('curves', []))}")
            print()
            print("Core 4-way ranking:")
            for r in cmp_rows:
                print(
                    f"{r['rank']}. {str(r['model']).upper():<7} "
                    f"MSE={float(r['mse_test']):.6f} "
                    f"(delta_vs_best={float(r['delta_vs_best']):.6f})"
                )
            rob = report.get("robustness_missing", {})
            if rob.get("enabled"):
                print()
                print("Missingness robustness (MCAR, train-median impute):")
                for row in rob.get("rows", []):
                    print(
                        f"rate={row['missing_rate']:.2f} "
                        f"DeepMix={row['deepmix_mse_mean']:.6f} (Δ{row['deepmix_delta_vs_clean']:+.6f}) "
                        f"qg-comp={row['qgcomp_mse_mean']:.6f} "
                        f"OLS={row['ols_mse_mean']:.6f}"
                    )
            robn = report.get("robustness_noise", {})
            if robn.get("enabled"):
                print()
                print("Noise robustness (additive Gaussian on exposures):")
                for row in robn.get("rows", []):
                    print(
                        f"sigma={row['noise_sigma']:.3f} "
                        f"DeepMix={row['deepmix_mse_mean']:.6f} (Δ{row['deepmix_delta_vs_clean']:+.6f}) "
                        f"qg-comp={row['qgcomp_mse_mean']:.6f} "
                        f"OLS={row['ols_mse_mean']:.6f}"
                    )
            fair = report.get("fairness", {})
            if fair.get("enabled"):
                print()
                print(
                    f"Fairness audit (threshold={fair['label_threshold']:.6f}, rule={fair['positive_label_rule']}):"
                )
                mit = fair.get("mitigation", {})
                if mit.get("enabled"):
                    print(
                        f"Mitigation: {mit.get('method')} on {','.join(mit.get('models', []))} "
                        f"(grid={mit.get('grid_size')}, iters={mit.get('max_iters')})"
                    )
                attrs = fair.get("attributes", {})
                for col, rec in attrs.items():
                    dm = rec.get("models", {}).get("deepmix", {})
                    dpd = dm.get("dpd")
                    eod = dm.get("equalized_odds_diff")
                    if dpd is None or eod is None:
                        continue
                    dm_mit = dm.get("mitigated", {})
                    if "dpd" in dm_mit and "equalized_odds_diff" in dm_mit:
                        print(
                            f"{col}: DeepMix DPD={dpd:.6f}->{dm_mit['dpd']:.6f} "
                            f"EOD={eod:.6f}->{dm_mit['equalized_odds_diff']:.6f}"
                        )
                    else:
                        print(f"{col}: DeepMix DPD={dpd:.6f} EOD={eod:.6f}")
            if args.out:
                print()
                print(f"Wrote report: {args.out}")
            if cmp_outputs:
                print(f"Wrote core4 comparison CSV: {cmp_outputs['comparison_csv']}")
                print(f"Wrote core4 comparison MD:  {cmp_outputs['comparison_md']}")
            if interactive_report_path is not None:
                print(f"Wrote interactive report: {interactive_report_path}")
        return 0

    raise AssertionError("unreachable")
