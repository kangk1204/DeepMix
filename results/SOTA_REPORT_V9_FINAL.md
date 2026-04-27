# DeepMix-ICL: Benchmark Report Synchronized to `full_bench_v9`

**Date:** 2026-04-24
**Scope:** 32 methods × 20 datasets × 3 seeds = **1854 evaluations**
**Statistical tests:** Friedman (all methods), paired Wilcoxon signed-rank (ICL vs each), Wilson 95% CI on wins.

## 1. Overall ranking (mean rank ± std across all (dataset, seed) tasks)

_Mean rank below is computed at the **(dataset, seed) task level** across all 32 methods that produced a result for each task; this is the rank reported in the `paired_stats.json` `rank_variance` block. The dataset-level Nemenyi rank in Section 8 (`biostat_stats.json` → `nemenyi.mean_ranks`) and the cluster-bootstrap rank CI in `biostat_stats.json` → `bootstrap_rank_ci` use a complete-case 29-method × 20-dataset matrix, so their numerical values differ from the values in this table by aggregation, not by inconsistency._

| Rank | Method | Mean rank | Rank std | Wins | Family |
|-----:|--------|----------:|---------:|-----:|--------|
| 1 | tabpfn | 2.00 | 1.56 | 31 | Foundation model |
| 2 | deepmix_icl ⭐ | 2.72 | 2.30 | 14 | **DeepMix + TabPFN backbone** |
| 3 | catboost | 5.97 | 3.92 | 1 | GBDT |
| 4 | super_learner | 6.80 | 2.73 | 0 | Stacked ensemble |
| 5 | bart | 7.05 | 3.10 | 0 | Tree (Bayesian) |
| 6 | deepmix_ens ⭐ | 8.67 | 3.32 | 0 | DeepMix family |
| 7 | random_forest | 9.42 | 3.68 | 1 | Tree ensemble |
| 8 | xgboost | 9.62 | 6.18 | 0 | GBDT |
| 9 | lightgbm | 10.25 | 6.34 | 2 | GBDT |
| 10 | deepmix_v3 ⭐ | 11.18 | 3.25 | 0 | DeepMix family |
| 11 | mlp | 11.28 | 5.44 | 0 | Deep tabular |
| 12 | gam | 13.97 | 6.30 | 0 | Smooth additive |
| 13 | svr | 14.77 | 5.16 | 0 | Kernel (SVR) |
| 14 | bkmr_r | 14.92 | 10.66 | 4 | — |
| 15 | ft_transformer | 16.83 | 7.96 | 0 | Deep tabular (Transformer) |
| 16 | bkmr | 17.05 | 11.69 | 5 | BKMR-surrogate (GP-ARD, **not** real BKMR MCMC) |
| 17 | krr_bkmr | 17.40 | 5.32 | 0 | Kernel |
| 18 | lasso | 18.10 | 3.66 | 0 | Linear L1 |
| 19 | adaptive_lasso | 18.23 | 4.20 | 0 | Linear (oracle) |
| 20 | elastic_net | 18.35 | 4.04 | 0 | Linear EN |
| 21 | ols | 18.48 | 3.69 | 0 | Linear |
| 22 | pls | 18.72 | 4.17 | 1 | Exposomics (latent) |
| 23 | decision_tree | 19.08 | 5.70 | 0 | Tree (single) |
| 24 | pcr | 22.02 | 5.36 | 0 | PCA-regression |
| 25 | qgcomp | 22.12 | 3.71 | 0 | Env-tox (quantile-g) |
| 26 | qgcomp_r | 22.35 | 3.39 | 0 | — |
| 27 | dml | 23.97 | 6.03 | 0 | Causal ML |
| 28 | ers | 24.08 | 3.27 | 0 | Env-tox (risk-score) |
| 29 | group_lasso | 28.15 | 5.64 | 1 | Structured sparse |
| 30 | wqs | 28.45 | 2.91 | 0 | Env-tox (quantile) |
| 31 | sparse_group_lasso | 28.55 | 1.51 | 0 | Hybrid sparse |
| 32 | wqs_r | 29.33 | 2.82 | 0 | — |

**Friedman test:** χ² = 480.41, p = 0.000, k_tasks = 21 → methods are not equivalent.

## 2. Paired Wilcoxon: deepmix_icl vs each competitor

H_alt (one-sided): DeepMix-ICL has lower RMSE.

| Competitor | n_pairs | ICL wins | Δ RMSE mean | p (ICL better) | Sig |
|------------|--------:|---------:|------------:|---------------:|:---:|
| sparse_group_lasso | 60 | 60 | -2.5245 | 0.0000 | *** |
| ers | 60 | 60 | -1.6776 | 0.0000 | *** |
| decision_tree | 60 | 60 | -1.2899 | 0.0000 | *** |
| krr_bkmr | 60 | 60 | -1.0743 | 0.0000 | *** |
| wqs | 60 | 60 | -26.9335 | 0.0000 | *** |
| qgcomp | 60 | 60 | -1.3043 | 0.0000 | *** |
| gam | 60 | 60 | -0.7310 | 0.0000 | *** |
| ft_transformer | 60 | 60 | -4.2812 | 0.0000 | *** |
| deepmix_v3 | 60 | 60 | -0.7921 | 0.0000 | *** |
| mlp | 60 | 59 | -0.7115 | 0.0000 | *** |
| svr | 60 | 59 | -1.9303 | 0.0000 | *** |
| deepmix_ens | 60 | 59 | -0.6338 | 0.0000 | *** |
| bart | 60 | 58 | -0.4111 | 0.0000 | *** |
| random_forest | 60 | 57 | -0.5034 | 0.0000 | *** |
| group_lasso | 60 | 58 | -1.6401 | 0.0000 | *** |
| dml | 60 | 58 | -1.3772 | 0.0000 | *** |
| pcr | 60 | 59 | -1.3659 | 0.0000 | *** |
| lasso | 60 | 58 | -1.1977 | 0.0000 | *** |
| qgcomp_r | 54 | 54 | -0.9846 | 0.0000 | *** |
| lightgbm | 60 | 56 | -0.6052 | 0.0000 | *** |
| ols | 60 | 58 | -1.1911 | 0.0000 | *** |
| xgboost | 60 | 56 | -0.5592 | 0.0000 | *** |
| adaptive_lasso | 60 | 58 | -1.1917 | 0.0000 | *** |
| elastic_net | 60 | 58 | -1.1903 | 0.0000 | *** |
| pls | 60 | 58 | -1.1958 | 0.0000 | *** |
| catboost | 60 | 55 | -0.3049 | 0.0000 | *** |
| bkmr | 60 | 51 | -2.4631 | 0.0000 | *** |
| super_learner | 60 | 55 | -0.1786 | 0.0000 | *** |
| wqs_r | 21 | 21 | -0.8824 | 0.0000 | *** |
| bkmr_r | 39 | 30 | -0.4979 | 0.0000 | *** |
| tabpfn | 60 | 16 | +0.0564 | 1.0000 | ns |

**Unadjusted paired Wilcoxon**: DeepMix-ICL is significantly better at α=0.05 vs 30 of 31 competitors (97%).

⚠️ These 31 independent Wilcoxon tests are a post-hoc approximation; the Nemenyi pairwise comparison (proper Friedman post-hoc) is more conservative. See `biostat_stats.json` → `nemenyi` for the rigorous answer. On `results/full_bench_v9`, the Nemenyi analysis uses **N=20 datasets** with **critical difference = 10.05** and shows DeepMix-ICL significantly outperforming 18 lower-ranked methods (gam, svr, bkmr, ft_transformer, krr_bkmr, adaptive_lasso, ols, lasso, elastic_net, pls, decision_tree, qgcomp, pcr, dml, ers, group_lasso, sparse_group_lasso, wqs), while remaining not significantly different from TabPFN, CatBoost, BART, Super Learner, DeepMix-Ens, XGBoost, Random Forest, LightGBM, MLP, and DeepMix-v3 at this sample size.

## 3. Axis 1 — Predictor (shared TabPFN backbone)

- Δ RMSE mean (ICL − TabPFN): +0.0564
- Paired Wilcoxon p (ICL better): 1.0000 → **ns**
- Interpretation: The paired task-seed test detects a small TabPFN edge; the dataset-level Nemenyi analysis is more conservative and should be used for rank-separation claims.

Within this benchmark artifact, TabPFN remains the strongest pure predictor by average rank, while DeepMix-ICL stays close in predictive error and adds mixture-analysis outputs that TabPFN alone does not provide. The supported claim here is integration, not predictor supremacy.

## 4. Axis 2 — Interpretable-mixture SOTA claim

Restrict comparison to methods delivering the full env-tox interpretability contract (gates/coefs + importance + uncertainty or selection):

| Rank (within class) | Method | Mean rank | Wins |
|--------------------:|--------|----------:|-----:|
| 1 | deepmix_icl ⭐ | 2.72 | 14 |
| 2 | deepmix_ens | 8.67 | 0 |
| 3 | deepmix_v3 | 11.18 | 0 |
| 4 | gam | 13.97 | 0 |
| 5 | bkmr | 17.05 | 5 |
| 6 | lasso | 18.10 | 0 |
| 7 | adaptive_lasso | 18.23 | 0 |
| 8 | elastic_net | 18.35 | 0 |
| 9 | pls | 18.72 | 1 |
| 10 | pcr | 22.02 | 0 |
| 11 | qgcomp | 22.12 | 0 |
| 12 | ers | 24.08 | 0 |
| 13 | group_lasso | 28.15 | 1 |
| 14 | wqs | 28.45 | 0 |
| 15 | sparse_group_lasso | 28.55 | 0 |

## 5. Env-tox methods decisively beaten (Wilcoxon)

| Method | Δ RMSE | p (ICL better) | Sig | Rank position |
|--------|-------:|---------------:|:---:|--------------:|
| bkmr | -2.4631 | 0.0000 | *** | 16 |
| wqs | -26.9335 | 0.0000 | *** | 30 |
| qgcomp | -1.3043 | 0.0000 | *** | 25 |
| ers | -1.6776 | 0.0000 | *** | 28 |
| gam | -0.7310 | 0.0000 | *** | 12 |
| adaptive_lasso | -1.1917 | 0.0000 | *** | 19 |
| group_lasso | -1.6401 | 0.0000 | *** | 29 |
| sparse_group_lasso | -2.5245 | 0.0000 | *** | 31 |
| pls | -1.1958 | 0.0000 | *** | 22 |
| pcr | -1.3659 | 0.0000 | *** | 24 |
| lasso | -1.1977 | 0.0000 | *** | 18 |
| elastic_net | -1.1903 | 0.0000 | *** | 20 |

_Note on `wqs` Δ RMSE magnitude: the Python `wqs` baseline averages weights/coefficients over 50 unconstrained Adam-bootstrapped fits (`deepmix.benchmark.baselines._fit_wqs`); on a small fraction of task-seeds the bootstrap yields very large `mean_beta`/`mean_intercept` values that inflate the RMSE on those cells and dominate the average Δ RMSE. The canonical R bridge `wqs_r` (rows where it converged) is the head-to-head reference for the magnitude of the WQS gap._

## 6. Feature-selection head-to-head (NHANES-like, 21 (scenario, seed) pairs)

Ground truth = synthetic `active_idx`. F1 mean ± std across the 21 NHANES-like evaluations in this run:

| Method | F1 mean ± std | Notes |
|--------|--------------:|-------|
| mlp | 0.952 ± 0.094 |  |
| catboost | 0.905 ± 0.140 |  |
| pls | 0.889 ± 0.090 |  |
| svr | 0.887 ± 0.101 |  |
| dml | 0.883 ± 0.109 |  |
| ols | 0.872 ± 0.100 |  |
| lasso | 0.868 ± 0.101 | linear L1 (saturates on linear truth) |
| elastic_net | 0.868 ± 0.101 | linear L1 (saturates on linear truth) |
| qgcomp | 0.863 ± 0.149 |  |
| adaptive_lasso | 0.863 ± 0.097 | linear L1 (saturates on linear truth) |

**Nuance:** On synthetic data whose ground-truth is mostly linear (NHANES-like simulator), linear L1 methods achieve F1 that ties or narrowly beats DeepMix-ICL. DeepMix-ICL's selection is competitive in F1; apparent variance differences vs BKMR (ICL std 0.16, BKMR std 0.38) were NOT statistically significant under Levene's test (W=2.11, p=0.15, n=21), so no extra variance-stability claim is made here. DeepMix-ICL's distinctive advantage is the combination of competitive F1 + calibrated BH-FDR p-values + conformal intervals + dose-response, which no other method offers together.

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

> On the task-level benchmark aggregation, DeepMix-ICL has **mean rank 2.72 of 32 methods** across 60 `(dataset, seed)` evaluations; on the dataset-level aggregation used for Nemenyi, its mean rank is **2.35 across 20 datasets**. Under the rigorous Nemenyi post-hoc test (α=0.05, critical difference `10.05`), DeepMix-ICL is **significantly better than 18 lower-ranked methods**, including every env-tox-specific or surrogate comparator in this benchmark, while remaining **not significantly different from TabPFN, CatBoost, BART, Super Learner, DeepMix-Ens, XGBoost, Random Forest, LightGBM, MLP, and DeepMix-v3** at this sample size. The defensible contribution is therefore not “best predictor overall,” but a **top-tier predictor-integrated mixture-analysis pipeline** that stays statistically close to TabPFN on predictive error while adding trained gates, conformal intervals, permutation-based FDR control, dose-response outputs, and publication-facing reporting.

## 9. Reproduction

```bash
pip install -e .

# Benchmark used for this report
SCIPY_ARRAY_API=1 python scripts/run_full_benchmark.py \
    --seeds 0,1,2 --epochs 200 --device cuda \
    --out results/full_bench_v9 --resume --checkpoint-every 1

# Summaries + stats
python scripts/summarize_full_bench.py --in results/full_bench_v9
python scripts/paired_stats.py --in results/full_bench_v9 \
    --reference deepmix_icl --alpha 0.05
python scripts/biostat_stats.py --in results/full_bench_v9 \
    --reference deepmix_icl
python scripts/publication_tables.py --in results/full_bench_v9

# Regenerate this report
python scripts/generate_final_report.py --in results/full_bench_v9 \
    --out results/SOTA_REPORT_V9_FINAL.md
```
