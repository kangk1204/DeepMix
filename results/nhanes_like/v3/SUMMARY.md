# DeepMix NHANES-like Benchmark — Final Report

Methods compared: 12  |  Scenarios: 2

## Scenario: easy

Best method: **deepmix_ens** (RMSE=1.0841)  ✅ DeepMix wins

| Method | RMSE ± std | R² | F1 | Sens | Spec | AUROC-sel | Time (s) |
|--------|------------|----|----|------|------|-----------|----------|
| deepmix_ens ⭐ | 1.084 ± 0.107 | 0.637 | 0.692 | 1.000 | 0.500 | 0.958 | 33.2 |
| mlp | 1.104 ± 0.074 | 0.614 | 1.000 | 1.000 | 1.000 | 1.000 | 1.1 |
| deepmix_v3 ⭐ | 1.124 ± 0.123 | 0.612 | 0.705 | 1.000 | 0.500 | 0.729 | 6.2 |
| xgboost | 1.128 ± 0.121 | 0.608 | 1.000 | 1.000 | 1.000 | 1.000 | 0.2 |
| random_forest | 1.157 ± 0.131 | 0.590 | 0.905 | 0.833 | 1.000 | 1.000 | 0.3 |
| ft_transformer | 1.361 ± 0.079 | 0.414 | 0.805 | 1.000 | 0.750 | 1.000 | 6.1 |
| krr_bkmr | 1.393 ± 0.212 | 0.415 | 0.641 | 0.500 | 1.000 | 1.000 | 0.3 |
| ols | 1.405 ± 0.183 | 0.398 | 0.905 | 0.833 | 1.000 | 1.000 | 0.0 |
| lasso | 1.408 ± 0.188 | 0.397 | 0.905 | 0.833 | 1.000 | 1.000 | 0.0 |
| elastic_net | 1.408 ± 0.188 | 0.397 | 0.905 | 0.833 | 1.000 | 1.000 | 0.0 |
| qgcomp | 1.437 ± 0.231 | 0.379 | 0.952 | 0.917 | 1.000 | 1.000 | 0.0 |
| wqs | 1.600 ± 0.260 | 0.227 | 0.667 | 0.500 | 1.000 | 0.688 | 3.0 |

- deepmix_ens: RMSE improvement over best baseline (mlp): **+1.80%**  (1.104 → 1.084)
- deepmix_v3: RMSE improvement over best baseline (mlp): **-1.84%**  (1.104 → 1.124)

## Scenario: hard

Best method: **deepmix_ens** (RMSE=1.1224)  ✅ DeepMix wins

| Method | RMSE ± std | R² | F1 | Sens | Spec | AUROC-sel | Time (s) |
|--------|------------|----|----|------|------|-----------|----------|
| deepmix_ens ⭐ | 1.122 ± 0.026 | 0.663 | 0.758 | 1.000 | 0.714 | 0.897 | 40.7 |
| deepmix_v3 ⭐ | 1.126 ± 0.016 | 0.660 | 0.843 | 1.000 | 0.833 | 0.837 | 7.4 |
| xgboost | 1.138 ± 0.025 | 0.654 | 0.429 | 0.278 | 1.000 | 0.992 | 0.2 |
| mlp | 1.170 ± 0.031 | 0.635 | 0.970 | 0.944 | 1.000 | 1.000 | 1.2 |
| random_forest | 1.241 ± 0.023 | 0.585 | 0.357 | 0.222 | 1.000 | 1.000 | 0.4 |
| ft_transformer | 1.395 ± 0.045 | 0.475 | 0.819 | 1.000 | 0.810 | 0.992 | 6.2 |
| elastic_net | 1.450 ± 0.060 | 0.441 | 0.836 | 0.722 | 1.000 | 1.000 | 0.0 |
| lasso | 1.450 ± 0.060 | 0.441 | 0.836 | 0.722 | 1.000 | 1.000 | 0.0 |
| ols | 1.453 ± 0.066 | 0.439 | 0.836 | 0.722 | 1.000 | 1.000 | 0.0 |
| qgcomp | 1.465 ± 0.076 | 0.431 | 0.800 | 0.667 | 1.000 | 1.000 | 0.0 |
| krr_bkmr | 1.489 ± 0.056 | 0.409 | 0.656 | 0.500 | 1.000 | 0.929 | 0.4 |
| wqs | 1.598 ± 0.073 | 0.314 | 0.500 | 0.333 | 1.000 | 0.702 | 2.8 |

- deepmix_ens: RMSE improvement over best baseline (xgboost): **+1.41%**  (1.138 → 1.122)
- deepmix_v3: RMSE improvement over best baseline (xgboost): **+1.07%**  (1.138 → 1.126)

## Overall ranking (lower mean RMSE across scenarios = better)

| Method | Mean RMSE |
|--------|-----------|
| deepmix_ens ⭐ | 1.103 |
| deepmix_v3 ⭐ | 1.125 |
| xgboost | 1.133 |
| mlp | 1.137 |
| random_forest | 1.199 |
| ft_transformer | 1.378 |
| lasso | 1.429 |
| elastic_net | 1.429 |
| ols | 1.429 |
| krr_bkmr | 1.441 |
| qgcomp | 1.451 |
| wqs | 1.599 |