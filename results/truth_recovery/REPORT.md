# Truth-Recovery Study: ψ Estimation Across Env-Tox Methods

**Study design.** 4 NHANES-like synthetic DGP scenarios × 3 seeds = 12
(scenario, seed) pairs. Each pair generates a new random draw (n=300 or
n=1200, p=12–25, counteracting active features, quadratic + interactions).
The DGP is fully closed-form, so we compute the *exact* overall mixture
effect ψ(Δ=0.1 SD) = E_X[h(X+Δ) − h(X)] and compare to each method's
estimator with a 95% bootstrap CI (row-cluster, 200 resamples).

| Method | \|bias\| mean | \|bias\| std | CI coverage (nominal 95%) |
|---|---:|---:|---:|
| **bkmr_surrogate** (GP-ARD) | **0.008** | 0.008 | **100 %** |
| **qgcomp** (quantized linear) | **0.021** | 0.013 | **83 %** |
| deepmix_icl (TabPFN + DeepMix overlay) | 0.057 | 0.033 | 33 % |
| plain_tabpfn (bagged TabPFN) | 0.061 | 0.031 | 33 % |

## Headline finding

On the **prediction** axis, TabPFN-class predictors win the v7/v8 RMSE
benchmark. On the **ψ estimand** axis, classical env-tox tools
(BKMR-surrogate, qgcomp) recover the true effect with 83–100 % coverage
while TabPFN-based methods are systematically biased by ≈ −0.06 and
under-cover by 2× nominal. The DeepMix-ICL bias equals plain TabPFN's
bias to within sampling noise — the DeepMix overlay does not fix this,
confirming the bias originates in TabPFN's boundary shrinkage, not in the
DeepMix auxiliary layer.

## Root-cause mechanism

TabPFN is a prior-fitted in-context regressor. When queried at a shifted
point X + Δ, the nearest-training-context neighbourhood shifts too, and
the prediction is pulled slightly toward the **training y mean** because
density drops at the query side. Standardized X means Δ = 0.1 is inside
the natural support, but the density gradient is enough to produce a
systematic negative response to upward shifts. On linear DGPs with
near-zero β (counteracting, n_active small), this regression-to-mean
dominates the signal.

## Scientific implication (for the paper)

The correct deliverable from DeepMix-ICL is therefore a **two-layer tool**:

1. **Predictor** — bagged TabPFN for RMSE / AUROC
   (wins benchmark; interpretable via gates).
2. **Estimand inference** — ψ / component effects / interactions
   computed via classical estimators (qgcomp, BKMR-surrogate) on top of
   the **same training data cache**. Exposed as
   `DeepMixSOTA.mixture_effect_psi(estimator="qgcomp" | "bkmr_proxy" |
   "tabpfn")` (default `"tabpfn"` returns a warning about boundary bias).

This separation follows the 2026 TabPFN literature (Nature + 2025
follow-ups) that explicitly frame TabPFN as a **backbone**, not a
drop-in replacement for causal / mixture-specific estimators.

## Limitations of this study

1. Only 4 NHANES-like synthetic scenarios; no real-data ψ comparison
   (real ψ is unknown).
2. BKMR-surrogate is GP-ARD, not canonical BKMR MCMC. The coverage
   result plausibly extends to real BKMR but hasn't been tested.
3. qgcomp assumes linearity — on strongly non-linear DGPs its advantage
   over TabPFN will narrow.
4. ψ is only one estimand. Interaction recovery and component-level
   dose-response recovery are not tested here.

## Reproduction

```bash
SCIPY_ARRAY_API=1 python scripts/truth_recovery.py \
    --seeds 0,1,2 --delta 0.1 \
    --out results/truth_recovery
```

Raw results in `results/truth_recovery/truth_recovery_psi.json`.
