"""
Semi-synthetic NHANES cohort for external validation.

Motivation: the methods paper's synthetic `nhanes_like` scenarios use
block-correlated MVN, which is a cartoon of real exposure-mixture
structure. A reviewer can reasonably ask: does DeepMix-ICL still win when
the exposure correlation matrix is drawn from a **real** NHANES sample?

This script:
  1. Loads real NHANES 2015-2018 blood metals (Lead, Cadmium, Mercury,
     Selenium, Manganese) + 4 covariates.
  2. Computes the empirical correlation Σ_emp of the log-transformed
     standardized exposures.
  3. Generates ``n_synthetic`` rows of X from MVN(0, Σ_emp), injecting
     a known ground-truth response with pre-specified active features,
     quadratic terms, and interactions (same h(·) template as the
     pure-synthetic scenarios).
  4. Runs DeepMix-ICL, plain TabPFN, BKMR-surrogate, qgcomp on this
     cohort and measures RMSE + ψ recovery (where ground truth ψ is
     closed-form from the DGP).

Output: ``results/semi_synthetic/{results.json, REPORT.md}``.
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("SCIPY_ARRAY_API", "1")
warnings.filterwarnings("ignore")

import numpy as np

from deepmix.api import DeepMixSOTA
from deepmix.benchmark.baselines import fit_baseline
from deepmix.data.nhanes import load_nhanes


def empirical_correlation(
    outcome: str = "bmi",
    data_dir: str | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Load NHANES and return the p×p correlation matrix of log-transformed
    standardized exposures plus their display names."""
    data = load_nhanes(
        outcome=outcome, standardize=True, log_transform_exposures=True,
        data_dir=data_dir,
    )
    X = np.asarray(data["X"], dtype=float)
    names = list(data["names"])
    Sigma = np.corrcoef(X, rowvar=False)
    # Symmetrize + PSD clip
    Sigma = (Sigma + Sigma.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(Sigma)
    eigvals = np.clip(eigvals, 1e-4, None)
    Sigma = eigvecs @ np.diag(eigvals) @ eigvecs.T
    return Sigma, names


def generate_semi_synthetic_cohort(
    Sigma: np.ndarray,
    n: int = 2000,
    n_active: int = 3,
    seed: int = 0,
    noise_sd: float = 1.0,
    covariates_q: int = 4,
) -> dict:
    """Generate a synthetic cohort whose exposure correlation matches Σ."""
    rng = np.random.default_rng(seed)
    p = Sigma.shape[0]

    # Covariates (same structure as the canonical simulator)
    age = rng.uniform(18, 80, size=n)
    sex = rng.integers(0, 2, size=n).astype(float)
    bmi = rng.lognormal(mean=np.log(26), sigma=0.18, size=n)
    smoke = rng.integers(0, 2, size=n).astype(float)
    C_raw = np.stack([age, sex, bmi, smoke], axis=1)[:, :covariates_q]
    C = (C_raw - C_raw.mean(axis=0)) / (C_raw.std(axis=0) + 1e-12)

    # Exposures sampled from the NHANES-derived correlation matrix.
    L = np.linalg.cholesky(Sigma + 1e-4 * np.eye(p))
    X = rng.normal(size=(n, p)) @ L.T

    # Ground-truth response: linear + quadratic + interactions on active features.
    active_idx = sorted(rng.choice(p, size=n_active, replace=False).tolist())
    beta_lin = np.zeros(p)
    beta_quad = np.zeros(p)
    signs = np.ones(n_active)
    signs[::2] = -1.0
    rng.shuffle(signs)
    coefs = rng.uniform(0.4, 0.9, size=n_active) * signs
    quads = rng.uniform(0.15, 0.30, size=n_active)
    for i, j in enumerate(active_idx):
        beta_lin[j] = coefs[i]
        beta_quad[j] = quads[i]

    pairs = []
    thetas = []
    if n_active >= 2:
        pool = [(i, j) for i in active_idx for j in active_idx if i < j]
        k = min(2, len(pool))
        if k > 0:
            idx = rng.choice(len(pool), size=k, replace=False)
            pairs = [pool[int(i)] for i in idx]
            thetas = list(rng.uniform(0.25, 0.45, size=k))

    def _h(xx: np.ndarray) -> np.ndarray:
        h = xx @ beta_lin
        h = h + (xx ** 2 - 1.0) @ beta_quad
        for (i, j), t in zip(pairs, thetas):
            h = h + t * xx[:, i] * xx[:, j]
        return h

    gamma_cov = rng.uniform(-0.5, 0.5, size=covariates_q)
    h_all = _h(X)
    eps = rng.normal(scale=noise_sd, size=n)
    y = h_all + C @ gamma_cov + eps

    # Train/test split
    perm = rng.permutation(n)
    n_tr = int(0.8 * n)
    tr_idx, te_idx = perm[:n_tr], perm[n_tr:]

    # True ψ(Δ=0.1): closed-form on the test set
    delta = 0.1
    psi_true = float(np.mean(_h(X[te_idx] + delta) - _h(X[te_idx])))

    return {
        "train": {"X": X[tr_idx].astype(np.float32),
                  "y": y[tr_idx].astype(np.float32),
                  "C": C[tr_idx].astype(np.float32)},
        "test": {"X": X[te_idx].astype(np.float32),
                 "y": y[te_idx].astype(np.float32),
                 "C": C[te_idx].astype(np.float32)},
        "truth": {
            "active_idx": active_idx,
            "beta_linear": beta_lin.tolist(),
            "beta_quadratic": beta_quad.tolist(),
            "interaction_pairs": pairs,
            "interaction_thetas": thetas,
            "psi_true_delta01": psi_true,
        },
    }


def eval_method(name: str, data: dict, delta: float = 0.1) -> dict:
    """RMSE + ψ̂ + bias + coverage for one method on the cohort."""
    tr, te = data["train"], data["test"]
    X, y, C = tr["X"], tr["y"], tr["C"]
    X_te, y_te, C_te = te["X"], te["y"], te["C"]
    psi_true = data["truth"]["psi_true_delta01"]

    if name == "deepmix_icl":
        sota = DeepMixSOTA(
            backend="tabpfn_hybrid", n_members=3, tabpfn_n_members=3,
            epochs=80, device="cpu",
            trainer_kwargs={"amp": False, "batch_size": 128,
                            "use_swa": False, "early_stopping_patience": 10},
        )
        sota.fit(X, y, C)
        yhat = sota.predict(X_te, C_te)
        psi = sota.mixture_effect_psi(X_te, C_te, delta_quantile=delta,
                                      estimator="qgcomp", n_bootstrap=200)
    else:
        r = fit_baseline(name, X, y, C)
        yhat = r.predict_fn(X_te, C_te)
        base = r.predict_fn(X_te, C_te)
        shifted = r.predict_fn(X_te + delta, C_te)
        psi_hat = float(np.mean(shifted - base))
        # Row bootstrap for CI
        rng = np.random.default_rng(0)
        n_te = len(base)
        boot = np.array([
            float(np.mean(shifted[rng.integers(0, n_te, n_te)] -
                          base[rng.integers(0, n_te, n_te)]))
            for _ in range(200)
        ])
        psi = {"psi_hat": psi_hat,
               "ci_low": float(np.percentile(boot, 2.5)),
               "ci_high": float(np.percentile(boot, 97.5))}

    rmse = float(np.sqrt(np.mean((y_te - yhat) ** 2)))
    covered = bool(psi["ci_low"] <= psi_true <= psi["ci_high"])
    return {
        "method": name,
        "rmse": rmse,
        "psi_true": psi_true,
        "psi_hat": psi["psi_hat"],
        "psi_bias": psi["psi_hat"] - psi_true,
        "ci_low": psi["ci_low"],
        "ci_high": psi["ci_high"],
        "covered": covered,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcome", default="bmi",
                    help="NHANES outcome used for correlation matrix")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n", type=int, default=1500, help="cohort size per seed")
    ap.add_argument("--n_active", type=int, default=3)
    ap.add_argument("--out", default="results/semi_synthetic")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]

    Sigma, names = empirical_correlation(outcome=args.outcome)
    print(f"NHANES {args.outcome}: exposure names = {names}")
    print(f"Correlation matrix ({len(names)}×{len(names)}):")
    print(np.round(Sigma, 2))

    rows = []
    for seed in seeds:
        print(f"\n>>> seed={seed}")
        data = generate_semi_synthetic_cohort(
            Sigma, n=args.n, n_active=args.n_active, seed=seed,
        )
        print(f"  active_idx={data['truth']['active_idx']}, "
              f"psi_true={data['truth']['psi_true_delta01']:+.4f}")
        for name in ["deepmix_icl", "qgcomp", "bkmr", "lasso"]:
            try:
                r = eval_method(name, data)
                rows.append({"seed": seed, **r})
                print(f"  {r['method']:<14} RMSE={r['rmse']:.3f}  "
                      f"ψ̂={r['psi_hat']:+.4f}  bias={r['psi_bias']:+.4f}  "
                      f"covered={r['covered']}")
            except Exception as e:
                print(f"  {name}: FAIL {type(e).__name__}: {str(e)[:100]}")

    (out_dir / "results.json").write_text(json.dumps(rows, indent=2))

    # Aggregate
    from collections import defaultdict
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for k in ("rmse", "psi_bias"):
            agg[r["method"]][k].append(r[k])
        agg[r["method"]]["coverage"].append(int(r["covered"]))
    print(f"\n=== Semi-synthetic NHANES ({args.outcome}) summary ===")
    print(f"{'Method':<16} {'RMSE':>12} {'|ψ bias|':>12} {'Coverage':>10}")
    for m in sorted(agg):
        d = agg[m]
        rmse_mean = np.mean(d["rmse"])
        bias_abs = np.mean(np.abs(d["psi_bias"]))
        cov = np.mean(d["coverage"])
        print(f"{m:<16} {rmse_mean:>12.3f} {bias_abs:>12.4f} {cov:>10.1%}")


if __name__ == "__main__":
    main()
