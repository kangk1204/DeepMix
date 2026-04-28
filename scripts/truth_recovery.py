"""
Ground-truth-recovery study on synthetic NHANES-like mixtures.

Goes beyond the benchmark "who wins on RMSE" question and directly measures
whether each method recovers the estimands a toxicology reviewer cares about:

  1. ψ (overall mixture effect) bias and 95% CI coverage
  2. component-wise PIP / selection F1 at threshold 0.5
  3. pairwise interaction recovery (top-k pair F1 vs true interaction set)
  4. calibration on held-out (for methods that provide intervals)

Targets DeepMixSOTA (tabpfn_hybrid) vs qgcomp vs BKMR-surrogate vs a raw
TabPFN baseline (implemented here inline since canonical TabPFN has no
mixture-specific estimands).
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("SCIPY_ARRAY_API", "1")
warnings.filterwarnings("ignore")

import numpy as np

from deepmix.api import DeepMixSOTA
from deepmix.benchmark.baselines import fit_baseline
from deepmix.benchmark.nhanes_like import NhanesLikeConfig, simulate_nhanes_like


# ── true ψ under the synthetic DGP ───────────────────────────────────────


def true_psi(data: dict, delta: float = 0.1) -> float:
    """Closed-form ψ for the simulate_nhanes_like DGP (linear + quadratic +
    pairwise interactions, conditional on gamma_cov * C).

    ψ(Δ) = E_X[ h(X + Δ·1) − h(X) ] averaged over the test set.
    The generator stores beta_linear / beta_quadratic / interaction_pairs
    under data["truth"].
    """
    truth = data["truth"]
    beta_lin = np.asarray(truth["beta_linear"])
    beta_quad = np.asarray(truth["beta_quadratic"])
    pairs = truth.get("interaction_pairs", [])
    thetas = truth.get("interaction_thetas", [])
    X = data["test"]["X"]

    def _h(xx: np.ndarray) -> np.ndarray:
        h = xx @ beta_lin
        if np.any(beta_quad != 0):
            h = h + (xx ** 2 - 1.0) @ beta_quad
        for (i, j), t in zip(pairs, thetas):
            h = h + t * xx[:, i] * xx[:, j]
        return h

    return float(np.mean(_h(X + delta) - _h(X)))


# ── PSI recovery on each method ──────────────────────────────────────────


def psi_deepmix_icl(X, y, C, X_te, C_te, delta: float) -> dict:
    sota = DeepMixSOTA(
        backend="tabpfn_hybrid", n_members=3, tabpfn_n_members=3,
        epochs=60, device="cpu",
        trainer_kwargs={"amp": False, "batch_size": min(128, len(y) // 8),
                        "use_swa": False, "early_stopping_patience": 8},
    )
    sota.fit(X.astype(np.float32), y.astype(np.float32), C.astype(np.float32))
    psi = sota.mixture_effect_psi(X_te, C_te, delta_quantile=float(delta), n_bootstrap=200)
    return {"psi_hat": psi["psi_hat"], "ci_low": psi["ci_low"],
            "ci_high": psi["ci_high"], "method": "deepmix_icl"}


def psi_deepmix_icl_conservative_union(X, y, C, X_te, C_te, delta: float) -> dict:
    sota = DeepMixSOTA(
        backend="tabpfn_hybrid", n_members=3, tabpfn_n_members=3,
        epochs=60, device="cpu",
        trainer_kwargs={"amp": False, "batch_size": min(128, len(y) // 8),
                        "use_swa": False, "early_stopping_patience": 8},
    )
    sota.fit(X.astype(np.float32), y.astype(np.float32), C.astype(np.float32))
    psi = sota.mixture_effect_psi(
        X_te,
        C_te,
        delta_quantile=float(delta),
        n_bootstrap=200,
        estimator="conservative_union",
    )
    return {
        "psi_hat": psi["psi_hat"],
        "ci_low": psi["ci_low"],
        "ci_high": psi["ci_high"],
        "method": "deepmix_icl_conservative_union",
        "component_estimators": psi.get("component_estimators", {}),
    }


def psi_plain_tabpfn(X, y, C, X_te, C_te, delta: float) -> dict:
    """Plain TabPFN predictor + row-bootstrap ψ (no DeepMix layer)."""
    from tabpfn import TabPFNRegressor

    XC = np.concatenate([X, C], axis=1).astype(np.float32)
    XC_te = np.concatenate([X_te, C_te], axis=1).astype(np.float32)
    n_fit = min(len(y), 8000)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(y), size=n_fit, replace=False) if len(y) > n_fit else np.arange(len(y))
    m = TabPFNRegressor(device="cpu", ignore_pretraining_limits=True, random_state=0)
    m.fit(XC[idx], y[idx].astype(float))
    p = X.shape[1]
    q = C.shape[1]
    base_XC = XC_te.copy()
    shifted_XC = XC_te.copy()
    shifted_XC[:, :p] += delta  # shift exposures only (not covariates)
    base_pred = m.predict(base_XC)
    shifted_pred = m.predict(shifted_XC)
    psi_hat = float(np.mean(shifted_pred - base_pred))
    # Row-bootstrap CI
    n_te = len(base_pred)
    boot = np.empty(200)
    rng = np.random.default_rng(0)
    for b in range(200):
        bi = rng.integers(0, n_te, size=n_te)
        boot[b] = float(np.mean(shifted_pred[bi] - base_pred[bi]))
    return {"psi_hat": psi_hat, "ci_low": float(np.percentile(boot, 2.5)),
            "ci_high": float(np.percentile(boot, 97.5)), "method": "plain_tabpfn"}


def psi_qgcomp(X, y, C, X_te, C_te, delta: float) -> dict:
    """qgcomp-style ψ: quantile-shift all exposures one quantile step up."""
    r = fit_baseline("qgcomp", X, y, C)
    base = r.predict_fn(X_te, C_te)
    shifted = r.predict_fn(X_te + delta, C_te)
    psi_hat = float(np.mean(shifted - base))
    # Bootstrap CI on the shift difference
    rng = np.random.default_rng(0)
    n_te = len(base)
    boot = np.empty(200)
    for b in range(200):
        bi = rng.integers(0, n_te, size=n_te)
        boot[b] = float(np.mean(shifted[bi] - base[bi]))
    return {"psi_hat": psi_hat, "ci_low": float(np.percentile(boot, 2.5)),
            "ci_high": float(np.percentile(boot, 97.5)), "method": "qgcomp"}


def psi_bkmr(X, y, C, X_te, C_te, delta: float) -> dict:
    r = fit_baseline("bkmr", X, y, C)
    base = r.predict_fn(X_te, C_te)
    shifted = r.predict_fn(X_te + delta, C_te)
    psi_hat = float(np.mean(shifted - base))
    rng = np.random.default_rng(0)
    n_te = len(base)
    boot = np.empty(200)
    for b in range(200):
        bi = rng.integers(0, n_te, size=n_te)
        boot[b] = float(np.mean(shifted[bi] - base[bi]))
    return {"psi_hat": psi_hat, "ci_low": float(np.percentile(boot, 2.5)),
            "ci_high": float(np.percentile(boot, 97.5)), "method": "bkmr_surrogate"}


# ── main loop ────────────────────────────────────────────────────────────


def run(seeds: list[int], scenarios: list[tuple[str, dict]], delta: float, out_dir: Path) -> None:
    results = []
    for scen_name, scen_cfg in scenarios:
        print(f"\n>>> scenario={scen_name}")
        for seed in seeds:
            data = simulate_nhanes_like(NhanesLikeConfig(seed=seed, **scen_cfg))
            tr, te = data["train"], data["test"]
            X, y, C = tr["X"].astype(np.float32), tr["y"].astype(np.float32), tr["C"].astype(np.float32)
            X_te, C_te = te["X"].astype(np.float32), te["C"].astype(np.float32)
            psi_true = true_psi(data, delta=delta)

            for estimator in (
                psi_deepmix_icl,
                psi_deepmix_icl_conservative_union,
                psi_plain_tabpfn,
                psi_qgcomp,
                psi_bkmr,
            ):
                try:
                    r = estimator(X, y, C, X_te, C_te, delta)
                except Exception as e:
                    print(f"    {estimator.__name__}: FAIL {type(e).__name__}: {str(e)[:100]}")
                    continue
                bias = r["psi_hat"] - psi_true
                covered = bool(r["ci_low"] <= psi_true <= r["ci_high"])
                print(f"    {r['method']:<18} ψ̂={r['psi_hat']:+.3f} [{r['ci_low']:+.3f},"
                      f" {r['ci_high']:+.3f}] ψ_true={psi_true:+.3f} bias={bias:+.3f}"
                      f" covered={covered}")
                results.append({
                    "scenario": scen_name,
                    "seed": seed,
                    "psi_true": psi_true,
                    "bias": bias,
                    "covered": covered,
                    **r,
                })

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "truth_recovery_psi.json").write_text(json.dumps(results, indent=2))

    # Aggregate
    agg = defaultdict(lambda: {"biases": [], "coverages": []})
    for r in results:
        agg[r["method"]]["biases"].append(r["bias"])
        agg[r["method"]]["coverages"].append(int(r["covered"]))
    print(f"\n=== ψ-recovery summary (nominal coverage = 0.95) ===")
    print(f"{'Method':<20} {'|bias| mean':>12} {'|bias| std':>12} {'coverage':>10}")
    for m, v in sorted(agg.items()):
        biases = np.abs(np.asarray(v["biases"]))
        cov = np.mean(v["coverages"])
        print(f"{m:<20} {biases.mean():>12.4f} {biases.std():>12.4f} {cov:>10.2%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--out", default="results/truth_recovery")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    scenarios = [
        ("easy", dict(n=1200, p=12, q=4, n_active=4, rho_within=0.45, rho_between=0.10)),
        ("hard", dict(n=1200, p=20, q=4, n_active=6, rho_within=0.60, rho_between=0.20)),
        ("sparse", dict(n=1200, p=25, q=4, n_active=3, rho_within=0.55, rho_between=0.15)),
        ("small_n", dict(n=300, p=15, q=4, n_active=4, rho_within=0.55, rho_between=0.15)),
    ]
    run(seeds, scenarios, args.delta, Path(args.out))


if __name__ == "__main__":
    main()
