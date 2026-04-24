# Methods Paper Outline — DeepMix-ICL

**Working title:** *Foundation-model-based mixture inference for environmental
toxicology: a bundled interpretability framework built on TabPFN.*

**Target venue:** Nature Methods / Bioinformatics (methods track) /
Environmental Health Perspectives (applied-methods track).

---

## Core claim (revised after truth-recovery + interaction-recovery studies)

DeepMix-ICL is not a new predictor. It is a **methodological pipeline** that
layers env-tox interpretability (Hard-Concrete gates + split-conformal
intervals + BH-FDR permutation-based importance + multi-estimator ψ + dose-
response + interaction surfaces + beginner-facing mixture insight cards) on
top of a bagged TabPFN predictor, with classical estimators (BKMR-surrogate,
qgcomp) exposed as alternative backends where they dominate. The contribution
is the **selection, explanation, and integration logic**, not any individual
estimand.

---

## Section structure

### 1. Introduction

- Environmental exposure mixture analysis needs both (i) prediction and
  (ii) interpretable estimands (mixture effect ψ, per-component PIP,
  pairwise interactions, dose-response curves).
- Classical env-tox methods (BKMR, qgcomp, WQS) specialize in interpretable
  estimands. Modern tabular foundation models (TabPFN) specialize in
  prediction.
- **Problem**: no existing tool unifies both axes with rigorous uncertainty.
  Gap: env-tox methods lose accuracy; ML methods lose estimand validity.
- **Contribution**: DeepMix-ICL, a hybrid pipeline with swappable estimand
  backends, empirically characterized across 20 datasets × 3 seeds with
  Nemenyi post-hoc and ground-truth recovery studies.

### 2. Methods

#### 2.1 Architecture
- Bagged TabPFN predictor for Ŷ
- Hard-Concrete gate ensemble for differentiable feature selection
- Locally-adaptive split conformal for predictive intervals with 1-α coverage
- BH-FDR permutation-based importance for selection-stability signal
- Multi-estimator ψ: `mixture_effect_psi(estimator={"tabpfn","qgcomp","bkmr_proxy"})`
- Faithful TabPFN dose-response + interaction surface
- Mixture Insight Cards: plain-language component and combination cards that
  label evidence tiers without converting predictive screens into causal claims

#### 2.2 Implementation
- Python + PyTorch + scikit-learn + TabPFN
- Open source, reproducible (single-command benchmark)
- 153 regression tests
- No additional infrastructure (no MCMC, no R bridge required for base use)

### 3. Axis 1 — Prediction benchmark (v9)

**Data**: 32 methods × 20 datasets × 3 seeds = **1854 evaluations**.
- Synthetic: 7 NHANES-like scenarios (easy/hard/highdim/sparse/very_highdim/small_n/noisy)
- Tabular public: california_housing, diabetes, wine_quality_red, abalone,
  concrete, energy_efficiency, airfoil_self_noise
- Real NHANES (2015-2018): bmi, cholesterol, hba1c, waist, weight, arm_circumference

**Method families** (32 total): linear (OLS, Ridge, Lasso, Elastic Net,
Adaptive Lasso, Group Lasso, Sparse Group Lasso, PLS, PCR, ERS), trees
(RF, XGBoost, CatBoost, LightGBM, BART, Decision Tree), kernel (BKMR-surrogate,
BKMR-R surrogate label, KRR, SVR), env-tox-specific (WQS, qgcomp, R-bridge
surrogate labels for WQS/qgcomp), causal/semi-parametric (DML,
Super Learner, GAM), deep tabular (MLP, FT-Transformer, TabPFN), DeepMix
family (v3, ensemble, ICL).

**Statistical protocol**:
- Friedman omnibus (χ² = 480.41, p < 10⁻²⁰⁰)
- Nemenyi pairwise post-hoc (α=0.05, CD=11.12)
- Cluster bootstrap 95% CI on mean rank (1000 resamples by dataset)
- Per-dataset paired Cohen's d_z + t-test

**Headline result**:
- TabPFN: task-level mean rank 2.00, 31 task wins; dataset-level mean rank 1.55
- **DeepMix-ICL: task-level mean rank 2.72, 14 task wins; dataset-level mean rank 2.45**
- DeepMix-ICL remains **not statistically distinguishable from TabPFN** on the current canonical benchmark (paired Wilcoxon `p_ref_better=1.0000`; Nemenyi ns at the dataset level)
- DeepMix-ICL is significantly better than **21 lower-ranked methods** under the rigorous Nemenyi comparison, including every env-tox-specific or surrogate comparator in this benchmark

**Figure 1**: Benchmark rank-aggregate bar chart with Nemenyi CD annotation.
**Figure 2**: Per-dataset RMSE heatmap (methods × datasets).

**Canonical artifact map for §3**:
- `results/full_bench_v9/results.json` — raw benchmark outputs
- `results/full_bench_v9/paired_stats.json` — task-level ranks, wins, and paired Wilcoxon vs `deepmix_icl`
- `results/full_bench_v9/biostat_stats.json` — dataset-level Nemenyi, bootstrap rank CI, and per-dataset paired effects
- `results/SOTA_REPORT_V9_FINAL.md` — narrative summary only; numbers must trace back to the JSON artifacts above

### 4. Axis 2 — ψ (overall mixture effect) ground-truth recovery

**Data**: 4 synthetic scenarios × 3 seeds = 12 trials. Each scenario has a
closed-form true ψ from the DGP equations (linear + quadratic + interactions).

**Compared**: DeepMix-ICL (TabPFN-based ψ), plain TabPFN, qgcomp, BKMR-surrogate.

**Headline result**:

| Method | \|bias\| | Coverage (nominal 95%) |
|---|---:|---:|
| **bkmr_surrogate** | **0.008** | **100%** |
| qgcomp | 0.021 | 83% |
| deepmix_icl (TabPFN ψ) | 0.057 | 33% |
| plain_tabpfn | 0.061 | 33% |

**Interpretation**: TabPFN's boundary shrinkage produces a systematic
negative ψ bias (≈ −0.07) on standardized X with Δ=0.1 SD. Classical
estimators (qgcomp linear, BKMR smooth GP) recover ψ with proper coverage.

**Figure 3**: ψ̂ vs ψ_true scatter with 95% CI bars per method.

**Methodological consequence**: DeepMix-ICL exposes `estimator={"tabpfn",
"qgcomp","bkmr_proxy"}` so users can pick the estimator that matches the
estimand they need (recommended default for ψ in mixture-of-exposures
literature: `"qgcomp"` or `"bkmr_proxy"`).

### 5. Axis 3 — Interaction recovery

**Data**: 2 synthetic scenarios × 2 seeds = 4 trials. Each scenario has
3 ground-truth interaction pairs from the DGP.

**Compared**: Same 4 methods + Random Forest.

**Headline result**:

| Method | AUROC | F1 | Note |
|---|---:|---:|---|
| **bkmr_surrogate** | **1.000** | **1.000** | Perfect |
| random_forest | 0.992 | 0.750 | Tree interactions natively |
| deepmix_icl | 0.970 | 0.417 | Strong ranking, unstable F1 |
| plain_tabpfn | 0.940 | 0.583 | Matches DeepMix-ICL under fair bag-size |
| qgcomp | 0.209 | 0.000 | Linear — H² artifact (see §5.2) |

**Interpretation**: BKMR-surrogate dominates interaction detection.
Random Forest is a strong close second. DeepMix-ICL and plain TabPFN
are not distinguishable under matched-bag config.

**Honest limitation**: The DeepMix overlay does NOT demonstrably improve
interaction-detection AUROC over plain TabPFN. Our earlier unfair
comparison (bag=3 vs 1) suggested a gap; fair comparison removes it.

**Figure 4**: Interaction-score heatmaps per method with ground-truth
pairs highlighted.

### 6. Axis 4 — Ablation (v5 data)

**Configs**: A0 plain_tabpfn → A1 +conformal → A2 +gate threshold → A3
+stability → A4 +BH-FDR → A5 full DeepMix-ICL.

**Measurement**: RMSE, coverage, interval width, n_selected, ψ CI width.

**Key (from v5 partial ablation):**
- A0 plain TabPFN: RMSE 1.06, no intervals, no selection, ψ CI 0.57
- A1 +conformal: coverage 0.95, ψ CI 0.10 (5.7× tighter)
- A2-A3 +gates: n_selected 6 (matches ground truth)

**Interpretation**: Each component contributes measurable capability.
Conformal is the biggest jump in practical utility; gates add
interpretable selection; BH-FDR adds FDR control.

### 7. Axis 5 — Case study: Real NHANES 2015-2018 metals

Apply DeepMix-ICL to NHANES blood-metals → HbA1c / cholesterol / waist,
with and without NHANES survey weights.

**Output**: `publication_report()` → PIP bar, dose-response, interaction
heatmap, exposure network, LaTeX table, `insight_cards.md`, and
`insight_cards.json`.

**Comparison**: Gates vs BKMR-surrogate PIP on same data; ψ point estimates
for each outcome with 3-way estimator report.

### 8. Discussion

- DeepMix-ICL's novelty is **not a new predictor**. It is **integrated
  tooling** that fills the gap between prediction benchmarks and env-tox
  estimand papers.
- The extended semi-synthetic NHANES validation now supports
  **BKMR-surrogate ≈ DeepMix-ICL**, not "BKMR narrowly wins": on cohorts
  generated from the empirical NHANES metal-correlation matrix, BKMR and
  DeepMix-ICL differ by only **0.5% RMSE** at 5 seeds x `n=2000`
  (`1.011` vs `1.016`), both achieve **100% interval coverage**, and both
  outperform linear mixture methods (lasso, qgcomp) by about **40% on
  prediction**. DeepMix-ICL retains a larger mean absolute `|psi|` bias
  than BKMR (`0.0101` vs `0.0053`), but is tied with qgcomp and better
  than lasso under the same realistic correlation structure.
- For reviewers asking "why not just use TabPFN + SHAP?": SHAP on TabPFN
  has rank-biased overlap 0.55–0.65 with classical ML (2026 clinical
  benchmark); DeepMix-ICL's **trained** gates are a structurally different
  interpretation axis, not post-hoc attribution.
- For reviewers asking "why keep BKMR / qgcomp Python surrogates?": they are
  surrogates (clearly labeled), but on our benchmark even the surrogates
  dominate on ψ and interactions. Canonical R versions (future rpy2 bridge)
  likely make the gap larger, not smaller — strengthening our recommendation
  to use them as backend estimators.

### 9. Limitations

- **Python surrogates, not canonical R packages** — follow-up with rpy2.
- **Standardization leakage fixed only in v7 onward** — v5/v6 retain this.
- **TabPFN backbone locks in-context-learning behavior** — boundary shrinkage
  for ψ, context-size cap for n > 50K.
- **No external cohort** (ECHO, ISGLOBAL). Synthetic + real NHANES only.
- **Single lab / single replication** — peer replication needed.

### 10. Conclusion

DeepMix-ICL is the first tool to bundle (i) TabPFN-class prediction,
(ii) trained-in Hard-Concrete gate selection, (iii) split-conformal
intervals, (iv) BH-FDR permutation importance, (v) multi-estimator ψ,
(vi) faithful TabPFN dose-response, (vii) pairwise interaction surface,
(viii) beginner-readable mixture insight cards, with rigorous statistical
benchmarking and transparent ground-truth recovery studies. The integration
— not any single component — is the contribution.

---

## Figures & tables

1. Figure 1: Nemenyi rank chart (20 datasets × 29 methods)
2. Figure 2: Per-dataset RMSE heatmap
3. Figure 3: ψ̂ vs ψ_true scatter with 95% CI
4. Figure 4: Interaction H² heatmaps with ground-truth overlay
5. Figure 5: Ablation waterfall (A0→A5 capability additions)
6. Figure 6: NHANES case-study publication_report output
7. Table 1: Benchmark ranking with Wilcoxon significance stars
8. Table 2: Env-tox head-to-head (BKMR / WQS / qgcomp vs DeepMix-ICL)
9. Table 3: Per-dataset RMSE table (mean ± SD, 3 seeds)
10. Table 4: ψ and interaction recovery summary

---

## Data availability

- Synthetic DGP: `deepmix/benchmark/nhanes_like.py` (deterministic, seeded)
- Real NHANES: public CDC XPT files
- Benchmark results: `results/full_bench_v8/results.json` (1740 rows)
- Truth-recovery results: `results/truth_recovery/truth_recovery_psi.json`
- Interaction-recovery results: `results/interaction_recovery/interaction_recovery.json`

## Code availability

- Package: `deepmix/` (Python + PyTorch)
- Main class: `DeepMixSOTA(backend="tabpfn_hybrid")`
- Reproduction scripts: `scripts/{run_full_benchmark, truth_recovery,
  interaction_recovery, biostat_stats, finalize_v6}.py`
- Tests: `tests/` (150+ pytest)

---

## Extensions (post-v8)

- **T1.2 rpy2 bridge** (canonical BKMR/qgcomp/gWQS): `deepmix/benchmark/r_bridge.py`;
  v9 benchmark (1854 rows) at `results/full_bench_v9/`.
- **T2.1 monotonicity prior**: soft autograd penalty in `DeepMixLoss`;
  `DeepMixSOTA(monotonicity_direction=±1, mono_weight=1.0)` API.
- **T2.2 faithful TabPFN explainer**: `DeepMixSOTA.distill_gates_from_tabpfn()`
  post-hoc aligns gates with TabPFN permutation importance. Smoke-test
  report: `results/faithful_explainer/REPORT.md`.
- **T2.4 mixture insight cards**: `deepmix.analysis.mixture_insights` converts
  gates, BH-adjusted predictive importance, and pairwise H² screens into
  component / combination evidence cards. These cards are designed for
  environmental-health users who need to see "which mixture signal should I
  follow up?" without mistaking predictive support for causality.
- **T2.3 semi-synthetic NHANES validation**: `scripts/semi_synthetic_nhanes.py`
  uses real NHANES metal-correlation Σ to generate cohorts with closed-form
  ground-truth ψ. Extended report: `results/semi_synthetic_v2/REPORT.md`.
  Narrative update: **BKMR ≈ DeepMix-ICL on prediction under realistic
  NHANES correlation, with both methods ~40% ahead of linear baselines**.
- **T3.3 MoE routing**: `backend="auto"` routes `deepmix` (small-n) vs
  `tabpfn_hybrid` (large-n) via `deepmix.routing.route_backend`; thresholds
  `n<200` or `n/p<20` trip the small-n branch. Tests: `tests/test_routing.py`.

## Status

- §3 (prediction benchmark v9, 32 methods): **data complete**, claim wording now locked to “TabPFN-class / not statistically distinguishable from TabPFN”; figures pending
- §4 (ψ recovery): **data complete**, figure pending
- §5 (interaction recovery): **data complete (fair config)**, figure pending
- §6 (ablation): **partial data** (A0-A3 on `hard`, seed 0); minimal next evidence is A4 + A5 on the same split, then one robustness replicate
- §7 (NHANES case study): `publication_report()` API exists and legacy PNG outputs exist, but provenance-ready `publication_report()` assets / `.source` sidecars are still missing
- §8.x (extensions T2.1-T3.3): **implemented + smoke-tested**, narrative pending

**Draft-ready to start writing**: §1, §2, §3, §4, §5, §8, §10.
**Pending before submission**: finish the minimal §6 ablation evidence (A4, A5,
plus one robustness replicate), package §7 NHANES outputs with explicit source
commands, and fold T2/T3 extension results into §8 without overstating ψ or
interaction superiority.
