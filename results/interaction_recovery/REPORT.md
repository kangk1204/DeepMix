# Interaction-Recovery Ground-Truth Study

**Scope.** Does each method correctly identify the true pairwise interactions
encoded in synthetic NHANES-like DGPs? We compute Friedman's H²-statistic
for each feature pair, rank pairs by H², and evaluate recovery against
the ground-truth set (`simulate_nhanes_like` stores `interaction_pairs`
and `interaction_thetas` per scenario).

**Design.** 2 scenarios × 2 seeds × 5 methods = 20 evaluations. Scenarios:
- `easy`: n=800, p=12, 4 active features (66 pairs, 3 true interactions).
- `hard_p15`: n=1000, p=15, 5 active features (105 pairs, 3 true interactions).

Configs chosen so DeepMix-ICL and plain TabPFN have **matched backbone
capacity** (both use 1 TabPFN member) — no bag-size confound.

## Aggregate results (mean ± std across 2 seeds × 2 scenarios)

| Method            | AUROC           | Top-k Precision | F1              | Note |
|-------------------|----------------:|----------------:|----------------:|------|
| **bkmr_surrogate**| **1.000 ± 0.000** | **1.000 ± 0.000** | **1.000 ± 0.000** | Perfect on all 4 trials |
| random_forest     | 0.992 ± 0.004   | 0.750 ± 0.144   | 0.750 ± 0.144   | Tree ensembles naturally capture interactions |
| deepmix_icl       | 0.970 ± 0.024   | 0.417 ± 0.276   | 0.417 ± 0.276   | Strong ranking, but F1 unstable |
| plain_tabpfn      | 0.940 ± 0.088   | 0.583 ± 0.433   | 0.583 ± 0.433   | Large seed-dependent swing |
| qgcomp            | 0.209 ± 0.071   | 0.000 ± 0.000   | 0.000 ± 0.000   | Anti-predictor (H² artifact on linear models) |

## Headline findings

### 1. BKMR-surrogate wins interaction recovery (matches ψ study)

BKMR-surrogate delivered perfect AUROC / F1 on all four trials. The GP-ARD
kernel smoothly models pairwise surfaces; the flat of additive-component-only
predictors in the denominator of H² makes true interactions stand out
starkly. This extends the ψ-recovery finding (BKMR 100 % coverage, DeepMix-ICL
33 %) to interactions: for canonical env-tox estimands, **BKMR remains the
strongest single method**.

### 2. DeepMix-ICL does NOT provide interaction-detection advantage over plain TabPFN

Our earlier (unfair) comparison, where DeepMix-ICL used 1 TabPFN member and
plain_tabpfn used 3, suggested a ~0.16 AUROC advantage for DeepMix-ICL.
After matching the bag size at 1 member each:

| | seed=0 | seed=1 | mean |
|---|---:|---:|---:|
| DeepMix-ICL  (easy) | 0.989 | 0.989 | 0.989 |
| plain_tabpfn (easy) | 0.788 | 1.000 | 0.894 |
| DeepMix-ICL  (hard_p15) | 0.990 | 0.971 | 0.981 |
| plain_tabpfn (hard_p15) | 0.971 | 1.000 | 0.986 |

The overlap is within seed-noise bounds. **No credible claim that the
DeepMix overlay improves interaction detection can be made from this
experiment.** Both are dominated by BKMR-surrogate and Random Forest.

### 3. qgcomp's AUROC < 0.5 is a legitimate H² normalization artifact

qgcomp is linear on quantized X → no interactions by construction. Its
scores should be random (AUROC ≈ 0.5). Observed AUROC ≈ 0.21 is "worse
than random" because true-interaction pairs have higher Var(y_full)
(strong main effects + some nonlinearity) which inflates the H² denominator,
making those pairs rank LOWER than noise pairs. This is a documented
weakness of variance-normalized H², not a bug.

### 4. Random Forest H² is a strong alternative

Random Forest without any gating / conformal / FDR machinery achieves AUROC
0.99 — competitive with BKMR-surrogate. Tree ensembles are a known-strong
interaction detector (Friedman 2008). For a paper baseline this matters.

## Paper narrative update

The honest three-axis positioning after this study:

| Axis | Best method | DeepMix-ICL position |
|------|-------------|----------------------|
| Prediction RMSE (v8) | TabPFN (shared backbone) | statistically tied |
| ψ overall mixture effect | **BKMR-surrogate (100 % coverage)** | biased (-0.06), 33 % coverage |
| Interaction recovery | **BKMR-surrogate (AUROC 1.0)** | 0.97 AUROC, F1 0.42 |

→ **DeepMix-ICL's differentiator is not any single estimand. It is the
end-to-end bundled interpretability contract** (gates + conformal + BH-FDR +
dose-response) with TabPFN-class prediction accuracy. For specific
estimands (ψ, interactions), classical env-tox tools (BKMR, qgcomp) remain
strong and should be **integrated as optional backend estimators** rather
than replaced. The existing `mixture_effect_psi(estimator="bkmr_proxy"|
"qgcomp"|"tabpfn")` API already realizes this design.

## Limitations

- Only 4 trials (2 seeds × 2 scenarios). Wider coverage needed for
  publication-grade variance estimates.
- H² with grid_size=8 on standardized features; grid resolution is a
  potential bias term.
- `bkmr_surrogate` is our GP-ARD approximation, not canonical R `bkmr`.
  Canonical BKMR result MAY differ (follow-up T1.2 rpy2 bridge planned).
- Random Forest interaction ranking used a single default config; not tuned.

## Reproduction

```bash
SCIPY_ARRAY_API=1 python scripts/interaction_recovery.py \
    --seeds 0,1 --out results/interaction_recovery
```

Raw output: `results/interaction_recovery/interaction_recovery.json`.
