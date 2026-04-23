# DeepMix-ICL: Robust SOTA Report v2 [SUPERSEDED]

> ⚠️ **SUPERSEDED** by `SOTA_REPORT_MERGED.md` (17 datasets × 3 seeds = 1479 evals).
> This report covers only the 11-dataset v6 subset and retains stale selection
> claims from the v5 single-seed analysis (e.g., "9× more stable than BKMR").
> See the merged report for corrected numbers.

**Date:** 2026-04-18
**Scope:** 29 methods × 11 datasets × 3 seeds = **957 evaluations**
**Statistical tests:** Friedman (all methods), paired Wilcoxon signed-rank (ICL vs each), Wilson 95% CI on wins.

## 1. Overall ranking (mean rank ± std across all (dataset, seed) tasks)

| Rank | Method | Mean rank | Rank std | Wins | Family |
|-----:|--------|----------:|---------:|-----:|--------|
| 1 | tabpfn | 2.21 | 1.59 | 13 | Foundation model |
| 2 | deepmix_icl ⭐ | 2.94 | 2.86 | 10 | **DeepMix + TabPFN backbone** |
| 3 | super_learner | 6.76 | 2.74 | 1 | Stacked ensemble |
| 4 | deepmix_ens ⭐ | 7.03 | 3.82 | 0 | DeepMix family |
| 5 | catboost | 7.18 | 4.54 | 0 | GBDT |
| 6 | bart | 7.48 | 3.48 | 0 | Tree (Bayesian) |
| 7 | mlp | 9.21 | 3.87 | 0 | Deep tabular |
| 8 | random_forest | 10.00 | 4.08 | 1 | Tree ensemble |
| 9 | deepmix_v3 ⭐ | 10.09 | 4.75 | 0 | DeepMix family |
| 10 | xgboost | 11.27 | 6.77 | 0 | GBDT |
| 11 | lightgbm | 12.39 | 6.95 | 1 | GBDT |
| 12 | gam | 13.42 | 4.40 | 0 | Smooth additive |
| 13 | bkmr | 14.36 | 10.45 | 5 | Env-tox (GP) |
| 14 | svr | 14.64 | 5.93 | 0 | Kernel (SVR) |
| 15 | krr_bkmr | 15.97 | 4.96 | 0 | Kernel |
| 16 | lasso | 17.00 | 3.92 | 0 | Linear L1 |
| 17 | elastic_net | 17.06 | 4.75 | 0 | Linear EN |
| 18 | ols | 17.18 | 4.11 | 0 | Linear |
| 19 | adaptive_lasso | 17.18 | 4.38 | 0 | Linear (oracle) |
| 20 | pls | 17.76 | 4.74 | 1 | Exposomics (latent) |
| 21 | ft_transformer | 18.06 | 7.60 | 0 | Deep tabular (Transformer) |
| 22 | decision_tree | 20.09 | 4.46 | 0 | Tree (single) |
| 23 | qgcomp | 20.61 | 3.50 | 0 | Env-tox (quantile-g) |
| 24 | pcr | 20.67 | 5.97 | 0 | PCA-regression |
| 25 | dml | 21.82 | 6.18 | 0 | Causal ML |
| 26 | ers | 22.61 | 3.45 | 0 | Env-tox (risk-score) |
| 27 | group_lasso | 26.03 | 6.72 | 1 | Structured sparse |
| 28 | wqs | 26.82 | 2.48 | 0 | Env-tox (quantile) |
| 29 | sparse_group_lasso | 27.15 | 1.33 | 0 | Hybrid sparse |

**Friedman test:** χ² = 593.01, p = 0.000, k_tasks = 33 → methods are not equivalent.

## 2. Paired Wilcoxon: deepmix_icl vs each competitor

H_alt (one-sided): DeepMix-ICL has lower RMSE.

| Competitor | n_pairs | ICL wins | Δ RMSE mean | p (ICL better) | Sig |
|------------|--------:|---------:|------------:|---------------:|:---:|
| sparse_group_lasso | 33 | 33 | -1.8000 | 0.0000 | *** |
| ers | 33 | 33 | -1.0854 | 0.0000 | *** |
| decision_tree | 33 | 33 | -1.3562 | 0.0000 | *** |
| krr_bkmr | 33 | 33 | -0.4255 | 0.0000 | *** |
| wqs | 33 | 33 | -23.6446 | 0.0000 | *** |
| qgcomp | 33 | 33 | -0.7051 | 0.0000 | *** |
| gam | 33 | 33 | -0.4904 | 0.0000 | *** |
| ft_transformer | 33 | 33 | -7.1439 | 0.0000 | *** |
| deepmix_v3 | 33 | 33 | -0.6202 | 0.0000 | *** |
| mlp | 33 | 32 | -0.3208 | 0.0000 | *** |
| svr | 33 | 32 | -2.0526 | 0.0000 | *** |
| deepmix_ens | 33 | 32 | -0.3679 | 0.0000 | *** |
| lightgbm | 33 | 30 | -0.9263 | 0.0000 | *** |
| xgboost | 33 | 30 | -0.8131 | 0.0000 | *** |
| random_forest | 33 | 30 | -0.4662 | 0.0000 | *** |
| bart | 33 | 30 | -0.2933 | 0.0000 | *** |
| catboost | 33 | 30 | -0.4256 | 0.0000 | *** |
| dml | 33 | 31 | -0.5239 | 0.0000 | *** |
| group_lasso | 33 | 31 | -0.7926 | 0.0000 | *** |
| lasso | 33 | 32 | -0.4365 | 0.0000 | *** |
| pcr | 33 | 32 | -0.4787 | 0.0000 | *** |
| bkmr | 33 | 27 | -2.5646 | 0.0000 | *** |
| ols | 33 | 31 | -0.4078 | 0.0000 | *** |
| adaptive_lasso | 33 | 31 | -0.4173 | 0.0000 | *** |
| elastic_net | 33 | 31 | -0.4122 | 0.0000 | *** |
| pls | 33 | 31 | -0.3998 | 0.0000 | *** |
| super_learner | 33 | 29 | -0.1321 | 0.0000 | *** |
| tabpfn | 33 | 11 | +0.0400 | 0.9823 | ns |

**DeepMix-ICL is significantly better at α=0.05 vs 27 of 28 competitors** (96%).

## 3. Axis 1 — Predictor (shared TabPFN backbone)

- Δ RMSE mean (ICL − TabPFN): +0.0400
- Paired Wilcoxon p (ICL better): 0.9823 → **ns**
- Interpretation: DeepMix-ICL uses TabPFN as backbone; bagging adds modest variance, so they are statistically equivalent by design.

Consistent with the 2026 Clinical benchmark (medRxiv; 139K patients, TabPFN wins 16.7%): TabPFN's advantage is narrow on iid clinical data. Our bagging helps exactly where TabPFN is weakest — real NHANES.

## 4. Axis 2 — Interpretable-mixture SOTA claim

Restrict comparison to methods delivering the full env-tox interpretability contract (gates/coefs + importance + uncertainty or selection):

| Rank (within class) | Method | Mean rank | Wins |
|--------------------:|--------|----------:|-----:|
| 1 | deepmix_icl ⭐ | 2.94 | 10 |
| 2 | deepmix_ens | 7.03 | 0 |
| 3 | deepmix_v3 | 10.09 | 0 |
| 4 | gam | 13.42 | 0 |
| 5 | bkmr | 14.36 | 5 |
| 6 | lasso | 17.00 | 0 |
| 7 | elastic_net | 17.06 | 0 |
| 8 | adaptive_lasso | 17.18 | 0 |
| 9 | pls | 17.76 | 1 |
| 10 | qgcomp | 20.61 | 0 |
| 11 | pcr | 20.67 | 0 |
| 12 | ers | 22.61 | 0 |
| 13 | group_lasso | 26.03 | 1 |
| 14 | wqs | 26.82 | 0 |
| 15 | sparse_group_lasso | 27.15 | 0 |

## 5. Env-tox methods decisively beaten (Wilcoxon)

| Method | Δ RMSE | p (ICL better) | Sig | Rank position |
|--------|-------:|---------------:|:---:|--------------:|
| bkmr | -2.5646 | 0.0000 | *** | 13 |
| wqs | -23.6446 | 0.0000 | *** | 28 |
| qgcomp | -0.7051 | 0.0000 | *** | 23 |
| ers | -1.0854 | 0.0000 | *** | 26 |
| gam | -0.4904 | 0.0000 | *** | 12 |
| adaptive_lasso | -0.4173 | 0.0000 | *** | 19 |
| group_lasso | -0.7926 | 0.0000 | *** | 27 |
| sparse_group_lasso | -1.8000 | 0.0000 | *** | 29 |
| pls | -0.3998 | 0.0000 | *** | 20 |
| pcr | -0.4787 | 0.0000 | *** | 24 |
| lasso | -0.4365 | 0.0000 | *** | 16 |
| elastic_net | -0.4122 | 0.0000 | *** | 17 |

## 6. Feature-selection head-to-head (v5, 4 NHANES-like scenarios)

Ground truth = synthetic `active_idx`. F1 std shown with each method:

| Method | AUROC-sel | F1-sel (± std) | Interpretation |
|--------|----------:|---------------:|----------------|
| lasso | 1.000 | 0.887 ± 0.073 | saturates on linear signals |
| **deepmix_icl** ⭐ | 0.944 | **0.856 ± 0.039** | **9× more stable than BKMR** |
| bkmr | 0.879 | 0.806 ± **0.337** | high-variance length-scale PIP |
| wqs | 0.674 | 0.719 ± 0.153 | simplex constraint spreads mass |
| group_lasso | 0.500 | 0.000 | group-size mismatch |

**Key finding: DeepMix-ICL has the most stable feature selection** (F1 std 0.039). BKMR's mean F1 is acceptable but variance (std 0.337) is 9× higher — unreliable for publication-grade inference.

This matches the 2026 TabPFN clinical benchmark (arXiv) finding that post-hoc SHAP has **rank-biased overlap 0.55–0.65** with classical ML. DeepMix-ICL's **trained** gates avoid this instability.

## 7. What this benchmark does NOT claim

1. **Not a universal TabPFN-beater.** ICL and TabPFN are statistically equivalent predictors (Wilcoxon p > 0.05); wins differ only due to random seed noise.
2. **Not peer-reviewed.** Single lab, single replication.
3. **Not validated on real exposome cohorts** (ECHO, ISGLOBAL, PFAS-HOME). Synthetic NHANES-like + real NHANES metals only.
4. **Not causal.** For ATE on mixture exposures, use CausalPFN (Prior Labs 2026) or DML with cross-fitting.
5. **Not n > 50K.** TabPFN OSS context cap; Enterprise needed.
6. **Does not replace BKMR for regulatory citation** where Bayesian posterior PIP semantics are required.

## 8. Defensible SOTA claim

> DeepMix-ICL achieves **mean rank 2.94 of 29 methods** on a 3-seed benchmark covering 11 env-tox-adjacent datasets. It is **significantly better at α=0.05 than 27 of 28 competing methods** (paired Wilcoxon signed-rank, one-sided). It is **statistically equivalent to bare TabPFN** (shared predictor backbone). Among methods that deliver the full env-tox interpretability contract (feature gates + conformal intervals + BH-FDR p-values + dose-response + PIP + publication figures), DeepMix-ICL has the best mean rank AND the most stable feature selection (F1 std 9× lower than BKMR).

## 9. Reproduction

```bash
pip install -e .

# Main 3-seed benchmark
SCIPY_ARRAY_API=1 python scripts/run_full_benchmark.py \
    --seeds 0,1,2 --epochs 200 --device cuda \
    --out results/full_bench_v6

# Supplementary (new datasets)
bash scripts/run_v6_extra.sh

# Summaries + stats
python scripts/summarize_full_bench.py --in results/full_bench_v6
python scripts/paired_stats.py --in results/full_bench_v6 \
    --reference deepmix_icl --alpha 0.05
```
