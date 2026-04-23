# DeepMix: Deep Learning Framework for Environmental Exposure Mixture Analysis

## Project Overview

Build **DeepMix**, a novel deep learning framework that replaces traditional environmental mixture analysis methods (BKMR, WQS, qgcomp) with a unified, end-to-end differentiable architecture. DeepMix simultaneously identifies the most important exposures within a mixture, models their nonlinear interactions, and predicts health outcomes — all in a single framework.

### Core Innovation

Unlike existing methods that either (a) assume linear weighted sums (WQS, qgcomp), (b) scale poorly with high-dimensional mixtures (BKMR), or (c) use deep learning as a black box with post-hoc interpretation (SHAP on generic NNs), DeepMix integrates **differentiable feature selection** directly into the architecture via a **dual-objective learning** strategy:

- **Supervised objective**: Selected exposure subset predicts health outcome Y
- **Self-supervised objective (Autoencoder principle)**: Selected exposure subset reconstructs the full mixture X, ensuring chosen exposures represent the overall mixture structure — not just outcome-correlated variables

This dual-objective design is novel in the environmental epidemiology context and produces interpretable mixture weights, dose-response curves, and interaction surfaces from a single trained model.

---

## Architecture Specification

### High-Level Architecture

```
Input: X ∈ ℝ^{n × p}  (n samples, p exposures)
       Y ∈ ℝ^{n}       (health outcome, continuous or binary)
       C ∈ ℝ^{n × q}   (q covariates: age, sex, BMI, etc.)

┌──────────────────────────────────────────────────────────┐
│  1. FEATURE GATE MODULE                                  │
│     Input: X (p exposures)                               │
│     Output: gate values g ∈ [0,1]^p, masked X̃ = g ⊙ X   │
│     Method: Stochastic Gates (STG) with Gumbel-softmax   │
│             or Concrete relaxation                        │
│     Sparsity: L0-norm approximation via hard-concrete    │
│               distribution                               │
└──────────────────────────────────────────────────────────┘
                         ↓
┌──────────────────────────────────────────────────────────┐
│  2. INTERACTION NETWORK                                  │
│     Input: X̃ (gated exposures) + C (covariates)          │
│     Architecture: Multi-layer MLP with residual          │
│                   connections                             │
│     Purpose: Learn nonlinear exposure-exposure and       │
│              exposure-covariate interactions              │
│     Output: shared hidden representation h               │
└──────────────────────────────────────────────────────────┘
                         ↓
┌──────────────────────────────────────────────────────────┐
│  3. DUAL-HEAD OUTPUT                                     │
│                                                          │
│  Head A — Prediction (Supervised)                        │
│     h → MLP → Ŷ                                          │
│     Loss: MSE (continuous Y) or BCE (binary Y)           │
│                                                          │
│  Head B — Reconstruction (Self-supervised)               │
│     h → MLP → X̂ ∈ ℝ^p                                   │
│     Loss: MSE(X, X̂) — reconstruct ALL p exposures       │
│     Purpose: Ensures selected features represent the     │
│              full mixture pattern, not just Y-correlated  │
│              variables                                   │
└──────────────────────────────────────────────────────────┘
```

### Loss Function

```
L_total = α · L_prediction(Y, Ŷ) + β · L_reconstruction(X, X̂) + λ · L_sparsity(g)

where:
  L_prediction  = MSE(Y, Ŷ) or BCE(Y, Ŷ)
  L_reconstruction = (1/p) · MSE(X, X̂)
  L_sparsity = Σ_j sigmoid(log_α_j - β_gate · log(-log_α_j / (1 - log_α_j)))
               (Hard-concrete CDF evaluated at 0, approximates L0 norm)

Hyperparameters:
  α: prediction loss weight (default 1.0)
  β: reconstruction loss weight (tunable, start 0.5)
  λ: sparsity penalty (tunable, controls number of selected features)
```

---

## Module-by-Module Implementation Details

### Module 1: Feature Gate (STG / Hard-Concrete)

```python
class FeatureGateModule(nn.Module):
    """
    Learnable stochastic gates for differentiable feature selection.
    
    Each exposure j has a learnable parameter μ_j.
    During training: sample z_j ~ HardConcrete(μ_j, β) ∈ [0, 1]
    During inference: g_j = min(1, max(0, sigmoid(μ_j)))
    
    The Hard-Concrete distribution stretches the Binary Concrete 
    distribution to include exact 0s and 1s, enabling true sparsity.
    """
    
    # Parameters:
    #   p: number of exposures
    #   temperature: Concrete distribution temperature (default 0.1)
    #   stretch_interval: (γ, ζ) = (-0.1, 1.1) to stretch beyond [0,1]
    
    # Forward pass:
    #   Training: sample from Hard-Concrete, clamp to [0,1]
    #   Eval: deterministic gate = hard_sigmoid(μ)
    
    # Key method: get_gates() → returns current gate values
    # Key method: regularization() → returns L0 penalty
    # Key method: get_selected_features(threshold=0.5) → binary mask
```

### Module 2: Interaction Network

```python
class InteractionNetwork(nn.Module):
    """
    Learns nonlinear interactions among gated exposures and covariates.
    
    Architecture:
      - Input: concat(X̃, C) where X̃ = g ⊙ X
      - Hidden layers: [128, 64, 32] with residual connections
      - Activation: GELU (smoother gradients than ReLU)
      - Normalization: BatchNorm after each layer
      - Dropout: 0.3 between layers
    
    Design choices:
      - Residual connections help gradient flow through gates
      - Moderate depth (3 layers) to avoid overfitting on 
        typical epidemiology sample sizes (n=500~5000)
      - BatchNorm stabilizes training with gated inputs
    """
```

### Module 3: Dual-Head Output

```python
class PredictionHead(nn.Module):
    """
    Head A: Predicts health outcome Y from shared representation.
    
    Architecture: h → Linear(32, 16) → GELU → Linear(16, 1)
    Output activation: None (continuous) or Sigmoid (binary)
    """

class ReconstructionHead(nn.Module):
    """
    Head B: Reconstructs full exposure matrix X from shared representation.
    
    Architecture: h → Linear(32, 64) → GELU → Linear(64, p)
    No output activation (exposures are typically continuous/standardized)
    
    Purpose: Forces the model to select exposures that are 
    *representative* of the full mixture, not just predictive of Y.
    This is the key novelty — combining Autoencoder reconstruction
    with supervised feature selection.
    """
```

### Full Model Integration

```python
class DeepMix(nn.Module):
    """
    Full DeepMix model integrating all modules.
    
    Forward pass:
      1. gates = FeatureGateModule(X)        # g ∈ [0,1]^p
      2. X_gated = gates * X                 # element-wise
      3. h = InteractionNetwork(X_gated, C)  # shared repr
      4. Y_hat = PredictionHead(h)           # outcome prediction
      5. X_hat = ReconstructionHead(h)       # mixture reconstruction
      return Y_hat, X_hat, gates
    
    Training loop should:
      1. Compute L_total with α, β, λ weighting
      2. Anneal λ (sparsity) — start low, increase gradually
         to let gates explore before being pushed to sparsity
      3. Track: prediction performance, reconstruction quality,
         number of active gates, gate value distribution
    """
```

---

## Training Strategy

### Hyperparameter Schedule

```
Phase 1 — Warm-up (first 20% of epochs):
  λ = 0 (no sparsity penalty)
  β = 1.0 (heavy reconstruction weight)
  Purpose: Let all gates stay open; learn good representations first

Phase 2 — Gate Selection (middle 60%):
  λ: linearly anneal from 0 → λ_max
  β = 0.5
  α = 1.0
  Purpose: Gradually close unimportant gates

Phase 3 — Fine-tuning (final 20%):
  λ = λ_max (fixed)
  β = 0.3
  α = 1.0
  Purpose: Refine predictions with selected feature subset
```

### Optimization

```
Optimizer: AdamW (weight_decay=1e-4)
Learning rate: 1e-3 with cosine annealing to 1e-5
Batch size: 64-256 depending on n
Early stopping: patience=20 on validation L_prediction
Gradient clipping: max_norm=1.0
```

### Cross-Validation

```
Outer CV: 5-fold for performance estimation
Inner CV: 5-fold for hyperparameter tuning (α, β, λ_max)
Repeat: 10 random seeds for stability assessment
```

---

## Post-Training Analysis Outputs

DeepMix must produce the following outputs to match/exceed BKMR functionality:

### 1. Mixture Weights (analogous to WQS weights / BKMR PIP)

```python
def get_mixture_weights(model):
    """
    Extract normalized gate values as mixture weights.
    
    Returns:
      - Raw gates: g_j for each exposure j
      - Normalized weights: w_j = g_j / Σ g_j (sum to 1)
      - Selection indicator: binary mask at threshold 0.5
      - Confidence intervals via bootstrap (resample data, 
        retrain, collect gate distributions)
    
    Visualization: Horizontal bar plot ranked by weight,
                   with bootstrap CI error bars
    """
```

### 2. Single-Exposure Dose-Response Curves (analogous to BKMR univariate h)

```python
def dose_response_single(model, X, exposure_idx, grid_points=50):
    """
    Fix all other exposures at median, vary exposure_j across 
    its observed range. Record predicted Y at each grid point.
    
    Returns: (exposure_values, predicted_Y, CI_lower, CI_upper)
    
    CI via: (a) bootstrap models, or (b) MC dropout at inference
    
    Visualization: Line plot with shaded CI band for each exposure
    """
```

### 3. Bivariate Interaction Surfaces (analogous to BKMR bivariate h)

```python
def interaction_surface(model, X, exp_i, exp_j, grid_size=30):
    """
    Create 2D grid varying exposures i and j, fix others at median.
    Predict Y at each grid point.
    
    Returns: (grid_i, grid_j, predicted_Y_matrix)
    
    Visualization: Contour plot or 3D surface plot
    Interaction test: Compare full model vs additive-only model
    """
```

### 4. Overall Mixture Effect (analogous to BKMR overall effect)

```python
def overall_mixture_effect(model, X, quantile_range=(0.25, 0.75)):
    """
    Simultaneously increase all exposures from reference quantile 
    to comparison quantile. Measure change in predicted Y.
    
    Steps:
      1. Set all exposures to 25th percentile → predict Y_low
      2. Set all exposures to 75th percentile → predict Y_high
      3. ΔY = Y_high - Y_low (with bootstrap CI)
      4. Repeat across quantile grid for cumulative effect curve
    
    Visualization: Point estimate with CI at each quantile comparison
    """
```

### 5. Feature Importance Ranking with Permutation Validation

```python
def permutation_importance(model, X, Y, n_repeats=100):
    """
    For each exposure j:
      1. Permute column j in test set
      2. Measure increase in prediction loss
      3. Compare with gate-based importance
    
    Purpose: Validate that gate-derived weights agree with
             model-agnostic permutation importance
    """
```

---

## Benchmarking Protocol

### Simulation Studies

Design simulation scenarios to demonstrate DeepMix advantages:

```
Scenario 1 — Linear mixture (WQS-favorable):
  Y = 0.3*x1 + 0.3*x2 + 0.2*x3 + 0*x4 + ... + 0*x10 + ε
  Expect: All methods comparable; DeepMix should match WQS

Scenario 2 — Nonlinear single-exposure effects:
  Y = sin(x1) + x2^2 + log(|x3|+1) + ε
  Expect: BKMR and DeepMix capture; WQS/qgcomp fail

Scenario 3 — Exposure-exposure interactions:
  Y = x1*x2 + x3*x4 + ε  (only interactions, no main effects)
  Expect: DeepMix captures via Interaction Network; BKMR partially; WQS/qgcomp fail

Scenario 4 — High-dimensional mixture (p=50, n=1000):
  Only 5 exposures are truly active
  Expect: DeepMix identifies correct 5 via gates; BKMR infeasible

Scenario 5 — Correlated exposures (r=0.7 within blocks):
  Mimics real environmental exposure correlation structure
  Test: Does reconstruction head help identify representative exposures
        within correlated blocks vs. supervised-only selection?

Scenario 6 — Mixed outcome types:
  Continuous and binary Y with same exposure structure
  Test: Prediction head flexibility
```

### Evaluation Metrics

```
Feature Selection Accuracy:
  - TPR (sensitivity): proportion of true active features selected
  - FPR (false positive rate): proportion of null features incorrectly selected  
  - F1 score for feature selection
  - Jaccard similarity with true active set

Prediction Performance:
  - MSE / RMSE (continuous Y)
  - AUC-ROC, Brier score (binary Y)
  - Compared against oracle model (trained on true active features only)

Mixture Weight Accuracy:
  - Correlation between estimated weights and true coefficients
  - Rank correlation (Spearman) of feature importance ordering

Dose-Response Curve Accuracy:
  - Integrated Squared Error between estimated and true dose-response
  - Coverage probability of confidence intervals

Computational Efficiency:
  - Wall-clock time vs BKMR across increasing p and n
  - GPU vs CPU comparison for DeepMix
```

### Comparison Methods

```
1. BKMR (R package: bkmr)
   - Hierarchical variable selection
   - Full run with default MCMC settings
   
2. WQS (R package: gWQS)
   - Weighted Quantile Sum regression
   - Both constrained (positive/negative) and unconstrained

3. qgcomp (R package: qgcomp)
   - Quantile-based g-computation
   - Both linear and nonlinear (bootstrap) versions

4. Elastic Net (sklearn)
   - Linear baseline with L1+L2 penalty
   
5. XGBoost + SHAP
   - Nonlinear baseline with post-hoc interpretation
   
6. DeepMix-Ablations:
   - DeepMix-NoRecon: α=1, β=0 (supervised-only, no reconstruction)
   - DeepMix-NoGate: No feature gate, full X → standard NN
   - DeepMix-Full: Complete model
   Purpose: Demonstrate value of each component
```

---

## Real Data Application

### Primary Dataset: NHANES

```
Data: National Health and Nutrition Examination Survey
Exposures: Urinary phthalate metabolites, heavy metals, 
           phenols, PFAs (p ≈ 20-40)
Outcomes: BMI, metabolic syndrome indicators, hormone levels
Covariates: Age, sex, race/ethnicity, income, smoking status
Sample size: n ≈ 2000-5000 per cycle

Preprocessing:
  - LOD imputation: LOD/√2 for values below detection limit
  - Log-transform exposures (right-skewed)
  - Standardize (mean=0, sd=1) for gate stability
  - Apply NHANES survey weights (discuss handling in DL context)
```

---

## Technical Requirements

### Implementation Stack

```
Language: Python 3.10+
Core: PyTorch 2.0+
Data: pandas, numpy, scipy
Visualization: matplotlib, seaborn, plotly
Comparison methods: rpy2 (to call R packages: bkmr, gWQS, qgcomp)
Experiment tracking: Weights & Biases (wandb)
Reproducibility: seed everything, config files (YAML)
```

### Project Structure

```
deepmix/
├── configs/
│   ├── default.yaml           # Default hyperparameters
│   ├── simulation.yaml        # Simulation study configs
│   └── nhanes.yaml            # Real data configs
├── deepmix/
│   ├── __init__.py
│   ├── model/
│   │   ├── __init__.py
│   │   ├── gates.py           # FeatureGateModule (STG/Hard-Concrete)
│   │   ├── interaction.py     # InteractionNetwork
│   │   ├── heads.py           # PredictionHead, ReconstructionHead
│   │   └── deepmix.py         # Full DeepMix model
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py         # Training loop with loss scheduling
│   │   ├── losses.py          # Composite loss with α, β, λ
│   │   └── scheduler.py       # Sparsity annealing scheduler
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── weights.py         # Mixture weight extraction + CI
│   │   ├── dose_response.py   # Single & bivariate dose-response
│   │   ├── overall_effect.py  # Overall mixture effect
│   │   └── permutation.py     # Permutation importance validation
│   ├── data/
│   │   ├── __init__.py
│   │   ├── simulation.py      # Simulation data generators
│   │   ├── nhanes.py          # NHANES data loader + preprocessing
│   │   └── preprocessing.py   # LOD handling, transforms, scaling
│   └── utils/
│       ├── __init__.py
│       ├── visualization.py   # All plotting functions
│       └── reproducibility.py # Seed management, config loading
├── scripts/
│   ├── run_simulation.py      # Full simulation benchmark
│   ├── run_nhanes.py          # Real data analysis
│   └── run_comparison.py      # Head-to-head vs BKMR/WQS/qgcomp
├── notebooks/
│   ├── 01_simulation_results.ipynb
│   ├── 02_nhanes_analysis.ipynb
│   └── 03_ablation_study.ipynb
├── tests/
│   ├── test_gates.py
│   ├── test_model.py
│   └── test_analysis.py
├── requirements.txt
└── README.md
```

---

## Key Design Decisions & Rationale

### Why Dual-Objective (Not Supervised-Only)?

Supervised-only feature selection (STG, LassoNet) picks variables most predictive of Y. In correlated exposure mixtures, this can miss the "representative" exposure within a correlated block, selecting whichever correlate happens to have the strongest marginal Y-association. The reconstruction head acts as a regularizer: among equally Y-predictive features, prefer those that also explain the mixture covariance structure. This mirrors how epidemiologists think — they want the exposure that "represents" a source/pathway, not just a statistical proxy.

### Why Not Just SHAP on a Standard NN?

SHAP provides feature attribution for a fixed model but doesn't influence feature selection during training. Gates create a hard information bottleneck — the model must learn to predict Y AND reconstruct X using only selected features. This is a stronger inductive bias than post-hoc attribution and produces cleaner, more interpretable results.

### Why Not Variational Autoencoder (VAE)?

VAE maps to a latent space that loses 1:1 correspondence with original exposures. DeepMix preserves the original feature space — gates select real, named exposures (e.g., "MEHP", "MEHHP"), making results directly interpretable for environmental health audiences. No latent space, no decoder ambiguity.

### Handling Survey Weights (NHANES)

NHANES uses complex survey design. Options:
1. Weighted loss: multiply each sample's loss by survey weight
2. Bootstrap with survey-aware resampling
3. Report both weighted and unweighted results
Recommend option 1 as primary, option 3 for sensitivity analysis.

---

## Expected Novelty Claims for Publication

1. **First dual-objective (prediction + reconstruction) deep feature selection framework for environmental mixture analysis**
2. **Differentiable feature gates that produce interpretable mixture weights in a single forward pass** (no post-hoc SHAP needed)
3. **Unified framework** replacing separate tools (BKMR for PIP, WQS for weights, BKMR for dose-response) with a single model
4. **Scalability to high-dimensional mixtures** (p>50) where BKMR is computationally infeasible
5. **Reconstruction-regularized selection** that identifies mixture-representative exposures, not just Y-predictive ones

---

## Target Journal

**Environment International** (IF ~13)
- Welcomes computational methods for environmental epidemiology
- Readership aligned with mixture analysis community
- Recent precedent for deep learning methods papers

Alternative: **Environmental Health Perspectives (EHP)**, **Exposome**
