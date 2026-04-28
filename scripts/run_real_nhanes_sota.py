"""
End-to-end DeepMix SOTA analysis on real NHANES data (metals→health outcomes).

Runs DeepMixSOTA + relevant baselines and prints a full diagnostic report.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path

import numpy as np

from deepmix.api import DeepMixSOTA
from deepmix.analysis.mixture_explanation import write_mixture_explanation_markdown
from deepmix.benchmark.baselines import fit_baseline
from deepmix.benchmark.metrics import classification_metrics, regression_metrics
from deepmix.data.nhanes import load_nhanes
from deepmix.utils.reproducibility import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--outcome",
        default="bmi",
        choices=["bmi", "cholesterol", "hba1c", "waist", "weight", "arm_circumference"],
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--n-members", type=int, default=5)
    parser.add_argument("--n-permutations", type=int, default=200)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tabpfn-subsample", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results/real_nhanes")
    args = parser.parse_args()

    seed_everything(args.seed)

    data = load_nhanes(outcome=args.outcome, standardize=True)
    X = data["X"].astype(np.float32)
    Y = data["Y"].astype(np.float32)
    C = data["C"].astype(np.float32)
    names = data["names"]
    cov_names = data["cov_names"]
    print(f"NHANES: n={data['n']}, p={data['p']} (metals={names}), q={data['q']} ({cov_names})")

    # 70/10/20 split (train/cal/test)
    n = len(Y)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    n_te = int(0.2 * n)
    n_cal = int(0.1 * n)
    te = perm[:n_te]
    cal = perm[n_te : n_te + n_cal]
    tr = perm[n_te + n_cal :]

    X_tr, Y_tr, C_tr = X[tr], Y[tr], C[tr]
    X_cal, Y_cal, C_cal = X[cal], Y[cal], C[cal]
    X_te, Y_te, C_te = X[te], Y[te], C[te]

    out_dir = Path(args.out) / args.outcome
    out_dir.mkdir(parents=True, exist_ok=True)
    source_command = "python " + " ".join(shlex.quote(arg) for arg in sys.argv)

    def _write_source(path: Path) -> None:
        path.with_suffix(path.suffix + ".source").write_text(source_command + "\n")

    # --- DeepMixSOTA ---
    print("\n=== DeepMixSOTA ===")
    t0 = time.time()
    sota = DeepMixSOTA(
        n_members=args.n_members,
        epochs=args.epochs,
        device=args.device,
        task="regression",
        backend="tabpfn_hybrid",
        tabpfn_subsample=args.tabpfn_subsample,
    )
    sota.fit(X_tr, Y_tr, C_tr, X_cal=X_cal, Y_cal=Y_cal, C_cal=C_cal)
    t_fit = time.time() - t0

    y_pred, lo, hi = sota.predict(X_te, C_te, return_interval=True)
    reg = regression_metrics(Y_te, y_pred)
    cov = float(np.mean((Y_te >= lo) & (Y_te <= hi)))
    width = float(np.mean(hi - lo))

    w = sota.mixture_weights()
    pv = sota.permutation_pvalues(X_te, Y_te, C_te, n_permutations=args.n_permutations)
    explanation = sota.explain_mixture(
        X_te,
        Y_te,
        C_te,
        names=names,
        n_permutations=args.n_permutations,
        top_k=min(10, len(names)),
        top_pairs=min(5, max(0, len(names) - 1)),
        dose_response_top_k=min(3, len(names)),
        dose_response_bootstrap=50,
        psi_estimators=("tabpfn", "qgcomp", "conservative_union"),
        seed=args.seed,
    )
    explanation_json = out_dir / "explain_mixture.json"
    explanation_md = out_dir / "explain_mixture.md"
    explanation_json.write_text(json.dumps(explanation, indent=2))
    write_mixture_explanation_markdown(explanation, explanation_md)
    _write_source(explanation_json)
    _write_source(explanation_md)

    publication_dir = out_dir / "publication_report"
    publication = sota.publication_report(
        X_te,
        Y_te,
        C_te,
        names=names,
        outdir=str(publication_dir),
        top_k=min(5, len(names)),
        top_pairs=min(3, max(0, len(names) - 1)),
        n_permutations=args.n_permutations,
    )
    for artifact in publication_dir.iterdir():
        if artifact.is_file() and not artifact.name.endswith(".source"):
            _write_source(artifact)

    deepmix_result = {
        "rmse": reg["rmse"],
        "r2": reg["r2"],
        "coverage": cov,
        "mean_interval_width": width,
        "fit_time_sec": t_fit,
        "mixture_weights": {
            "names": names,
            "gate_mean": w["gate_mean"].tolist(),
            "selection_freq": w["selection_freq"].tolist(),
            "importance": w["importance"].tolist(),
            "selected": w["selected"].tolist(),
            "ci_lower": w["ci_lower"].tolist(),
            "ci_upper": w["ci_upper"].tolist(),
        },
        "pvalues": {
            "names": names,
            "raw": pv["pvalue"].tolist(),
            "bh_adjusted": pv["pvalue_bh"].tolist(),
            "rejected": pv["rejected"].tolist(),
            "importance": pv["importance"].tolist(),
        },
        "metadata": {"tabpfn": getattr(sota, "_tabpfn_metadata", {})},
        "explain_mixture": {
            "json": str(explanation_json),
            "markdown": str(explanation_md),
        },
        "publication_report": {
            "outdir": str(publication_dir),
            "artifacts": sorted(str(path) for path in publication_dir.iterdir() if path.is_file()),
        },
    }
    print(f"DeepMixSOTA | RMSE={reg['rmse']:.4f} R²={reg['r2']:.3f} Coverage={cov:.3f} Width={width:.3f}  time={t_fit:.1f}s")
    for j, nm in enumerate(names):
        print(f"  {nm:<12} | gate={w['gate_mean'][j]:.3f} freq={w['selection_freq'][j]:.2f} "
              f"p={pv['pvalue'][j]:.3f} BH={pv['pvalue_bh'][j]:.3f} "
              f"{'SIGNIFICANT' if pv['rejected'][j] else ''}")

    # --- Baselines ---
    print("\n=== Baselines ===")
    baseline_results = {}
    for name in ["ols", "elastic_net", "random_forest", "xgboost", "krr_bkmr", "wqs", "qgcomp", "mlp", "ft_transformer"]:
        try:
            t0 = time.time()
            seed_everything(args.seed)
            r = fit_baseline(name, X_tr, Y_tr, C_tr, device=args.device)
            elapsed = time.time() - t0
            yhat = r.predict_fn(X_te, C_te)
            reg_b = regression_metrics(Y_te, yhat)
            baseline_results[name] = {
                "rmse": reg_b["rmse"],
                "r2": reg_b["r2"],
                "fit_time_sec": elapsed,
                "importance": r.importance.tolist(),
                "selected": r.selected.tolist(),
            }
            print(f"{name:<16} | RMSE={reg_b['rmse']:.4f} R²={reg_b['r2']:.3f} time={elapsed:.1f}s")
        except Exception as e:
            print(f"{name:<16} | FAILED: {type(e).__name__}: {e}")

    # Save everything
    out_path = out_dir / "report.json"
    with out_path.open("w") as f:
        json.dump(
            {
                "outcome": args.outcome,
                "names": names,
                "cov_names": cov_names,
                "deepmix": deepmix_result,
                "baselines": baseline_results,
                "split_sizes": {"train": len(tr), "cal": len(cal), "test": len(te)},
                "n_exposures": data["p"],
                "n_covariates": data["q"],
            },
            f,
            indent=2,
        )
    _write_source(out_path)
    print(f"\nReport saved: {out_path}")


if __name__ == "__main__":
    main()
