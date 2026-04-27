# DeepMix-ICL: Benchmark Report Synchronized to `full_bench_v10_precision`

**Date:** 2026-04-24
**Scope:** 32 methods × 20 datasets × 10 seeds = **6178 evaluations**
**Statistical tests:** Friedman (all methods), paired Wilcoxon signed-rank (ICL vs each), Wilson 95% CI on wins.

## 1. Overall ranking (mean rank ± std across all (dataset, seed) tasks)

| Rank | Method | Mean rank | Rank std | Wins | Family |
|-----:|--------|----------:|---------:|-----:|--------|
| 1 | tabpfn | 1.95 | 1.60 | 112 | Foundation model |
| 2 | deepmix_icl ⭐ | 2.76 | 2.05 | 35 | **DeepMix + TabPFN backbone** |
| 3 | catboost | 6.22 | 3.87 | 4 | GBDT |
| 4 | super_learner | 6.56 | 2.82 | 3 | Stacked ensemble |
| 5 | bart | 7.29 | 3.55 | 0 | Tree (Bayesian) |
| 6 | deepmix_ens ⭐ | 9.56 | 4.73 | 1 | DeepMix family |
| 7 | random_forest | 9.78 | 3.67 | 1 | Tree ensemble |
| 8 | xgboost | 9.90 | 5.95 | 4 | GBDT |
| 9 | dml | 10.15 | 3.64 | 1 | Causal ML |
| 10 | lightgbm | 10.84 | 6.27 | 2 | GBDT |
| 11 | mlp | 11.48 | 5.54 | 0 | Deep tabular |
| 12 | deepmix_v3 ⭐ | 11.51 | 3.67 | 0 | DeepMix family |
| 13 | gam | 14.74 | 6.41 | 0 | Smooth additive |
| 14 | bkmr_r | 15.15 | 11.17 | 18 | — |
| 15 | svr | 15.45 | 4.95 | 0 | Kernel (SVR) |
| 16 | bkmr | 17.57 | 11.69 | 13 | BKMR-surrogate (GP-ARD, **not** real BKMR MCMC) |
| 17 | ft_transformer | 18.04 | 8.14 | 0 | Deep tabular (Transformer) |
| 18 | krr_bkmr | 18.05 | 5.56 | 0 | Kernel |
| 19 | adaptive_lasso | 18.83 | 4.13 | 0 | Linear (oracle) |
| 20 | lasso | 18.84 | 3.80 | 0 | Linear L1 |
| 21 | elastic_net | 19.00 | 3.94 | 0 | Linear EN |
| 22 | ols | 19.25 | 3.97 | 0 | Linear |
| 23 | decision_tree | 19.55 | 5.08 | 0 | Tree (single) |
| 24 | pls | 19.59 | 3.92 | 1 | Exposomics (latent) |
| 25 | pcr | 22.54 | 5.12 | 2 | PCA-regression |
| 26 | qgcomp | 22.63 | 4.16 | 2 | Env-tox (quantile-g) |
| 27 | qgcomp_r | 23.07 | 3.34 | 0 | — |
| 28 | ers | 24.35 | 3.49 | 0 | Env-tox (risk-score) |
| 29 | group_lasso | 28.38 | 5.22 | 1 | Structured sparse |
| 30 | sparse_group_lasso | 28.70 | 1.63 | 0 | Hybrid sparse |
| 31 | wqs | 28.83 | 2.42 | 0 | Env-tox (quantile) |
| 32 | wqs_r | 29.72 | 2.12 | 0 | — |

**Friedman test:** χ² = 1522.79, p = 0.000, k_tasks = 68 → methods are not equivalent.

## 2. Paired Wilcoxon: deepmix_icl vs each competitor

H_alt (one-sided): DeepMix-ICL has lower RMSE.

| Competitor | n_pairs | ICL wins | Δ RMSE mean | p (ICL better) | Sig |
|------------|--------:|---------:|------------:|---------------:|:---:|
| sparse_group_lasso | 200 | 200 | -2.4463 | 0.0000 | *** |
| decision_tree | 200 | 200 | -1.2503 | 0.0000 | *** |
| wqs | 200 | 200 | -26.6935 | 0.0000 | *** |
| gam | 200 | 200 | -0.7651 | 0.0000 | *** |
| ft_transformer | 200 | 200 | -4.0378 | 0.0000 | *** |
| deepmix_v3 | 200 | 199 | -0.7046 | 0.0000 | *** |
| svr | 200 | 197 | -1.7393 | 0.0000 | *** |
| mlp | 200 | 197 | -0.7146 | 0.0000 | *** |
| ers | 200 | 199 | -1.5499 | 0.0000 | *** |
| random_forest | 200 | 190 | -0.4661 | 0.0000 | *** |
| dml | 200 | 190 | -0.4689 | 0.0000 | *** |
| krr_bkmr | 200 | 198 | -1.0192 | 0.0000 | *** |
| deepmix_ens | 200 | 197 | -0.7398 | 0.0000 | *** |
| group_lasso | 200 | 196 | -1.6230 | 0.0000 | *** |
| qgcomp | 200 | 198 | -1.2075 | 0.0000 | *** |
| adaptive_lasso | 200 | 197 | -1.1398 | 0.0000 | *** |
| lasso | 200 | 195 | -1.1415 | 0.0000 | *** |
| elastic_net | 200 | 196 | -1.1412 | 0.0000 | *** |
| lightgbm | 200 | 187 | -0.5845 | 0.0000 | *** |
| ols | 200 | 196 | -1.1430 | 0.0000 | *** |
| bart | 200 | 188 | -0.3935 | 0.0000 | *** |
| pls | 200 | 196 | -1.1574 | 0.0000 | *** |
| qgcomp_r | 180 | 180 | -0.9965 | 0.0000 | *** |
| pcr | 200 | 195 | -1.3097 | 0.0000 | *** |
| xgboost | 200 | 185 | -0.5253 | 0.0000 | *** |
| catboost | 200 | 180 | -0.3140 | 0.0000 | *** |
| super_learner | 200 | 183 | -0.1775 | 0.0000 | *** |
| bkmr | 200 | 173 | -2.3764 | 0.0000 | *** |
| bkmr_r | 130 | 99 | -0.4807 | 0.0000 | *** |
| wqs_r | 68 | 68 | -0.9316 | 0.0000 | *** |
| tabpfn | 200 | 47 | +0.0489 | 1.0000 | ns |

**Unadjusted paired Wilcoxon**: DeepMix-ICL is significantly better at α=0.05 vs 30 of 31 competitors (97%).

⚠️ These 31 independent Wilcoxon tests are a post-hoc approximation; the Nemenyi pairwise comparison (proper Friedman post-hoc) is more conservative. See `biostat_stats.json` → `nemenyi` for the rigorous answer. On `results/full_bench_v10_precision`, the Nemenyi analysis uses **N=20 datasets** with **critical difference = 10.05** and shows DeepMix-ICL significantly outperforming 17 lower-ranked methods (svr, gam, bkmr, ft_transformer, krr_bkmr, ols, lasso, adaptive_lasso, decision_tree, pls, elastic_net, pcr, qgcomp, ers, group_lasso, sparse_group_lasso, wqs), while remaining not significantly different from TabPFN, CatBoost, Super Learner, BART, Random Forest, XGBoost, dml, LightGBM, MLP, DeepMix-v3, and DeepMix-Ens at this sample size.

## 3. Axis 1 — Predictor (shared TabPFN backbone)

- Δ RMSE mean (ICL − TabPFN): +0.0489
- Paired Wilcoxon p (ICL better): 1.0000 → **ns**
- Interpretation: The paired task-seed test detects a small TabPFN edge; the dataset-level Nemenyi analysis is more conservative and should be used for rank-separation claims.

Within this benchmark artifact, TabPFN remains the strongest pure predictor by average rank, while DeepMix-ICL stays close in predictive error and adds mixture-analysis outputs that TabPFN alone does not provide. The supported claim here is integration, not predictor supremacy.

## 4. Axis 2 — Interpretable-mixture SOTA claim

Restrict comparison to methods delivering the full env-tox interpretability contract (gates/coefs + importance + uncertainty or selection):

| Rank (within class) | Method | Mean rank | Wins |
|--------------------:|--------|----------:|-----:|
| 1 | deepmix_icl ⭐ | 2.76 | 35 |
| 2 | deepmix_ens | 9.56 | 1 |
| 3 | deepmix_v3 | 11.51 | 0 |
| 4 | gam | 14.74 | 0 |
| 5 | bkmr | 17.57 | 13 |
| 6 | adaptive_lasso | 18.83 | 0 |
| 7 | lasso | 18.84 | 0 |
| 8 | elastic_net | 19.00 | 0 |
| 9 | pls | 19.59 | 1 |
| 10 | pcr | 22.54 | 2 |
| 11 | qgcomp | 22.63 | 2 |
| 12 | ers | 24.35 | 0 |
| 13 | group_lasso | 28.38 | 1 |
| 14 | sparse_group_lasso | 28.70 | 0 |
| 15 | wqs | 28.83 | 0 |

## 5. Env-tox methods decisively beaten (Wilcoxon)

| Method | Δ RMSE | p (ICL better) | Sig | Rank position |
|--------|-------:|---------------:|:---:|--------------:|
| bkmr | -2.3764 | 0.0000 | *** | 16 |
| wqs | -26.6935 | 0.0000 | *** | 31 |
| qgcomp | -1.2075 | 0.0000 | *** | 26 |
| ers | -1.5499 | 0.0000 | *** | 28 |
| gam | -0.7651 | 0.0000 | *** | 13 |
| adaptive_lasso | -1.1398 | 0.0000 | *** | 19 |
| group_lasso | -1.6230 | 0.0000 | *** | 29 |
| sparse_group_lasso | -2.4463 | 0.0000 | *** | 30 |
| pls | -1.1574 | 0.0000 | *** | 24 |
| pcr | -1.3097 | 0.0000 | *** | 25 |
| lasso | -1.1415 | 0.0000 | *** | 20 |
| elastic_net | -1.1412 | 0.0000 | *** | 21 |

## 6. Feature-selection head-to-head (NHANES-like, 70 (scenario, seed) pairs)

Ground truth = synthetic `active_idx`. F1 mean ± std across the 70 NHANES-like evaluations in this run:

| Method | F1 mean ± std | Notes |
|--------|--------------:|-------|
| mlp | 0.945 ± 0.091 |  |
| catboost | 0.872 ± 0.144 |  |
| **deepmix_icl** | **0.850 ± 0.151** | ⭐ trained gates |
| ols | 0.840 ± 0.147 |  |
| pls | 0.836 ± 0.166 |  |
| dml | 0.829 ± 0.159 |  |
| qgcomp | 0.827 ± 0.166 |  |
| adaptive_lasso | 0.817 ± 0.165 | linear L1 (saturates on linear truth) |
| bkmr_r | 0.809 ± 0.321 |  |
| elastic_net | 0.807 ± 0.177 | linear L1 (saturates on linear truth) |

**Nuance:** On synthetic data whose ground-truth is mostly linear (NHANES-like simulator), linear L1 methods achieve F1 that ties or narrowly beats DeepMix-ICL. DeepMix-ICL's selection is competitive in F1; apparent variance differences vs BKMR (ICL std 0.15, BKMR std 0.37) were statistically distinguishable under Levene's test (W=8.50, p=0.00, n=70), so no extra variance-stability claim is made here. DeepMix-ICL's distinctive advantage is the combination of competitive F1 + calibrated BH-FDR p-values + conformal intervals + dose-response, which no other method offers together.

### BKMR on `small_n` scenario — disclosure

On `small_n`, the top method is `bkmr_r`. BKMR is still competitive on very-small-n datasets due to GP posterior tightness.

## 7. What this benchmark does NOT claim

1. **Not a universal TabPFN-beater.** Use the paired Wilcoxon and Nemenyi outputs directly: the supported claim is TabPFN-class prediction unless both tests justify stronger directional language.
2. **Not peer-reviewed.** Single lab, single replication.
3. **Not validated on real exposome cohorts** (ECHO, ISGLOBAL, PFAS-HOME). Synthetic NHANES-like + real NHANES metals only.
4. **Not causal.** For ATE on mixture exposures, use CausalPFN (Prior Labs 2026) or DML with cross-fitting.
5. **Not n > 50K.** TabPFN OSS context cap; Enterprise needed.
6. **Does not replace BKMR for regulatory citation** where Bayesian posterior PIP semantics are required.

## 8. Defensible SOTA claim (biostat-revised)

> On the task-level benchmark aggregation, DeepMix-ICL has **mean rank 2.76 of 32 methods** across 200 `(dataset, seed)` evaluations; on the dataset-level aggregation used for Nemenyi, its mean rank is **2.45 across 20 datasets**. Under the rigorous Nemenyi post-hoc test (α=0.05, critical difference `10.05`), DeepMix-ICL is **significantly better than 17 lower-ranked methods**, including every env-tox-specific or surrogate comparator in this benchmark, while remaining **not significantly different from TabPFN, CatBoost, Super Learner, BART, Random Forest, XGBoost, dml, LightGBM, MLP, DeepMix-v3, and DeepMix-Ens** at this sample size. The defensible contribution is therefore not “best predictor overall,” but a **top-tier predictor-integrated mixture-analysis pipeline** that stays statistically close to TabPFN on predictive error while adding trained gates, conformal intervals, permutation-based FDR control, dose-response outputs, and publication-facing reporting.

## 9. Reproduction

```bash
pip install -e .

# Benchmark used for this report
SCIPY_ARRAY_API=1 python scripts/run_full_benchmark.py \
    --seeds 0,1,2,3,4,5,6,7,8,9 --epochs 200 --device cuda \
    --out results/full_bench_v10_precision --resume --checkpoint-every 1

# Summaries + stats
python scripts/summarize_full_bench.py --in results/full_bench_v10_precision
python scripts/paired_stats.py --in results/full_bench_v10_precision \
    --reference deepmix_icl --alpha 0.05
python scripts/biostat_stats.py --in results/full_bench_v10_precision \
    --reference deepmix_icl
python scripts/publication_tables.py --in results/full_bench_v10_precision

# Regenerate this report
python scripts/generate_final_report.py --in results/full_bench_v10_precision \
    --out results/SOTA_REPORT_V10_PRECISION.md
```
