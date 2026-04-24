# DeepMix: Interpretable Deep-Learning Pipeline for Environmental Exposure Mixture Analysis

DeepMix is an end-to-end differentiable framework that pairs a modern tabular
predictor (TabPFN-bagged in the recommended `deepmix_icl` configuration) with
a dedicated environmental-toxicology interpretability layer: Hard-Concrete
feature gates, ensemble-stability selection, split-conformal predictive
intervals, and permutation-based importance scoring with BH-FDR control.

## Scope of claims (important)

- **DeepMix-ICL ties TabPFN on pure prediction by construction** (it uses
  TabPFN as its bagged predictor). It is **not** a novel predictor.
- Among baselines that deliver the full env-tox interpretability contract
  (gates / conformal intervals / permutation-based FDR / dose-response),
  DeepMix-ICL has the best mean rank on our 17-dataset × 3-seed benchmark
  (see `results/SOTA_REPORT.md`).
- **All environmental-mixture baselines in this repo are in-Python
  approximations or surrogates**, not the canonical R / MCMC / simplex-QP
  implementations. Specifically:
  * `bkmr` is a GP-ARD surrogate (sklearn `GaussianProcessRegressor`) —
    not the R `bkmr` MCMC posterior.
  * `wqs` is a softmax-over-weights gradient-descent approximation — not
    the R `gWQS` bootstrap-repeated-hold-out implementation.
  * `qgcomp` is a linear model on quantized exposures — not the R
    `qgcomp` joint-effect estimator.
  * `bart` is shrinkage + subsampling gradient-boosted trees — not the R
    `BART`/`dbarts` posterior.
  If you need a head-to-head against the canonical R tools, call them
  via rpy2 — the in-Python baselines in `deepmix/benchmark/baselines.py`
  are designed for relative comparison, not to replace those packages.

## Why DeepMix

- **Differentiable feature selection** via Hard-Concrete gates on per-exposure
  learned embeddings, trained end-to-end (not post-hoc SHAP on a black-box).
- **FT-Transformer-style encoder** with a [CLS] token and gated attention
  bias, so closed gates cannot influence the prediction path.
- **Hybrid predictor + interpretability** (`backend="tabpfn_hybrid"`):
  TabPFN-bagged prediction for modern tabular accuracy + DeepMix gates
  for env-tox interpretation. The two components are trained jointly on
  the same data. Note: DeepMix gates are a faithful explanation of the
  DeepMix-ensemble prediction, and an *approximate* explanation of the
  TabPFN ensemble — both are fit on the same (X, Y) but have separate
  model parameters. This is an honest limitation of the hybrid design.
- **Deep ensemble + stability selection + SWA + EMA + mixed precision** for
  reliable, reproducible inference.
- **Rigorous uncertainty**: split-conformal predictive intervals with
  exchangeable coverage, bootstrap/ensemble CIs on mixture weights, and
  per-feature permutation-based importance scoring with Benjamini–Hochberg
  FDR control.
- **Beginner-readable mixture cards**: `publication_report()` now emits
  `insight_cards.md` and `insight_cards.json`, turning gates, BH-adjusted
  predictive screens, and pairwise interaction-priority scores into concise
  component and combination follow-up statements.

## Benchmark summary (17 datasets × 3 seeds, v7 leakage-free)

See `results/SOTA_REPORT.md` for the full rigorous analysis including:
- Friedman omnibus test (χ² = 974.82, p < 10⁻¹⁰⁰)
- Nemenyi post-hoc with Critical Difference at α=0.05
- Cluster-bootstrap 95% CI on mean rank
- Per-dataset Cohen's d_z for paired effect sizes

Headline numbers (mean rank out of 29 methods):
- TabPFN: 2.04 (shared backbone with DeepMix-ICL)
- DeepMix-ICL: 2.59 (statistically equivalent to TabPFN; uniquely best
  among methods with full interpretability contract)
- BKMR-surrogate (GP-ARD): 15.65 — beaten under Nemenyi CD (p < 0.05)

## Architecture

```
Input: X (n×p exposures), Y (n outcome), C (n×q covariates)

┌─ ExposureSubnetBank (vectorized per-exposure MLP) ─────────┐
│  X (batch, p) → H (batch, p, d_embed)                      │
└────────────────────────────────────────────────────────────┘
                           │
┌─ FeatureGateModule (Hard-Concrete, per-exposure) ──────────┐
│  g ∈ [0,1]^p  (differentiable, L0-approx, bimodality reg)  │
│  H_gated = H ⊙ g                                            │
└────────────────────────────────────────────────────────────┘
                           │
┌─ FTEncoder (transformer w/ [CLS] + gated attention bias) ──┐
│  [CLS, H_gated, Cov_tokens] → L layers × (attn + FFN)       │
│  attn_logits += log(g) for exposure positions (closed ⇒ ~0) │
│  z_pred = Linear(LN(CLS))                                   │
└────────────────────────────────────────────────────────────┘
                           │
             ┌─ PredictionHead ────────────┐
             │  z_pred → Ŷ (MSE / BCE)     │
             ├─ ReconstructionHead ────────┤
             │  H (ungated) → X̂ (MSE/p)   │
             └─────────────────────────────┘

L_total = α·MSE(Y,Ŷ) + β·MSE(X,X̂) + λ·L0(g) + γ·bimodal(g)
```

## Installation

```bash
cd 09_DeepMixAutoencoder
pip install -e .
```

## Quick start (end-to-end SOTA pipeline)

```python
import numpy as np
from deepmix.api import DeepMixSOTA

rng = np.random.default_rng(0)
n, p, q = 2000, 20, 4
X = rng.normal(size=(n, p)).astype(np.float32)
C = rng.normal(size=(n, q)).astype(np.float32)
Y = (0.5*X[:, 0] - 0.4*X[:, 3] + 0.3*X[:, 0]*X[:, 3]
     + rng.normal(scale=0.5, size=n)).astype(np.float32)

sota = DeepMixSOTA(n_members=5, epochs=300, device="cuda")
sota.fit(X, Y, C)

# Prediction with conformal intervals
y_pred, lo, hi = sota.predict(X, C, return_interval=True)

# Mixture weights + stability
w = sota.mixture_weights()
print(w["selected"], w["selection_freq"], w["importance"])

# p-values + BH-FDR correction
rep = sota.report(X[-400:], Y[-400:], C[-400:], n_permutations=200)
print(rep["pvalues"]["rejected"], rep["pvalues"]["pvalue_bh"])
print(rep["validation"]["coverage"], rep["validation"]["rmse"])
```

## Running the benchmark

```bash
# Reproducible SOTA evaluation against all baselines
python scripts/run_nhanes_like_v3.py \
    --scenarios easy,hard,highdim,sparse \
    --seeds 0,1,2,3,4 \
    --epochs 300 --device cuda \
    --out results/nhanes_like/final
```

## Repository layout

```
09_DeepMixAutoencoder/
├── deepmix/
│   ├── api.py                  # High-level DeepMixSOTA
│   ├── model/
│   │   ├── exposure_subnet.py  # Vectorized per-exposure MLP bank
│   │   ├── gates.py            # Hard-Concrete feature gates
│   │   ├── ft_encoder.py       # FT-Transformer encoder (new in v3)
│   │   ├── attention.py        # Legacy single-layer encoder
│   │   ├── heads.py            # Prediction & Reconstruction heads
│   │   └── deepmix.py          # Full DeepMix model
│   ├── training/
│   │   ├── losses.py           # Composite loss
│   │   ├── scheduler.py        # 3-phase annealing
│   │   └── trainer.py          # AMP + EMA + SWA + early stop + ensemble
│   ├── analysis/
│   │   ├── weights.py          # Mixture weights + bootstrap
│   │   ├── conformal.py        # Split conformal prediction
│   │   ├── pvalues.py          # Permutation p-values + BH
│   │   ├── stability.py        # Stability selection
│   │   ├── dose_response.py
│   │   ├── overall_effect.py
│   │   └── permutation.py
│   ├── benchmark/
│   │   ├── nhanes_like.py      # Realistic NHANES-style simulator
│   │   ├── baselines.py        # OLS, RF, XGB, WQS, qgcomp, MLP, FT-Tx, ...
│   │   └── metrics.py          # Regression / classification / selection
│   ├── data/                    # NHANES loader + preprocessing
│   └── utils/                   # Visualization + reproducibility
├── scripts/
│   ├── run_nhanes_like_v3.py   # SOTA benchmark runner
│   ├── run_simulation.py        # Classical S1–S6
│   ├── run_nhanes.py            # Real NHANES metals-BMI analysis
│   └── run_comparison.py        # Legacy comparison script
└── tests/                       # 150+ pytest tests (contract + robustness + bench)
```

## Tests

```bash
python -m pytest tests/ -v
```

## Interpretability outputs

For any trained `DeepMixSOTA` model:

| Artifact                      | API                                  |
|-------------------------------|---------------------------------------|
| Mixture weights + CI + freq   | `sota.mixture_weights()`              |
| 90% predictive intervals      | `sota.predict(..., return_interval=True)` |
| Permutation p-values + BH-FDR | `sota.permutation_pvalues(...)`       |
| Full diagnostics report       | `sota.report(X_val, Y_val, C_val)`    |
| Beginner insight cards        | `sota.publication_report(...)`        |
| Single-feature dose–response  | `analysis.dose_response_single(model, X, idx)` |
| Bivariate interaction surface | `analysis.interaction_surface(model, X, i, j)` |
| Overall mixture ΔY            | `analysis.overall_mixture_effect(model, X)`    |

## Training recipe (defaults in `DeepMixSOTA`)

| Component           | Setting                                    |
|---------------------|--------------------------------------------|
| Encoder             | FT-Transformer, 3 layers, d=32, heads=4    |
| Per-exposure subnet | 2-layer MLP (vectorized), SiLU, dropout 0.1 |
| Optimizer           | AdamW, lr=1e-3, wd=1e-4                    |
| LR schedule         | Linear warmup → cosine annealing           |
| Mixed precision     | AMP on CUDA                                |
| Weight averaging    | EMA (0.995) + SWA from 85% of epochs       |
| Mixup               | α=0.15 on Phase 1–2                        |
| Gate schedule       | 3-phase: warmup→select→fine-tune           |
| Sparsity λ          | scales as `max(0.15, 4/p)`                 |
| Bimodality γ        | 0.8                                        |
| Ensemble            | 5 members (different seeds)                |
| Conformal           | locally-adaptive, 10% calibration          |
