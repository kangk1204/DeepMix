# DeepMix NHANES-like Benchmark — Final Report

Methods compared: 12  |  Scenarios: 4

## Scenario: easy

Best method: **deepmix_ens** (RMSE=1.0796)  ✅ DeepMix wins

| Method | RMSE ± std | R² | F1 | Sens | Spec | AUROC-sel | Time (s) |
|--------|------------|----|----|------|------|-----------|----------|
| deepmix_ens ⭐ | 1.080 ± 0.084 | 0.627 | 0.956 | nan | 0.950 | 0.975 | 37.3 |
| deepmix_v3 ⭐ | 1.096 ± 0.079 | 0.615 | 0.784 | nan | 0.700 | 0.744 | 7.1 |
| mlp | 1.110 ± 0.061 | 0.600 | 1.000 | nan | 1.000 | 1.000 | 1.6 |
| xgboost | 1.117 ± 0.097 | 0.603 | 0.971 | nan | 1.000 | 1.000 | 16.3 |
| random_forest | 1.145 ± 0.104 | 0.584 | 0.914 | nan | 1.000 | 1.000 | 0.4 |
| ft_transformer | 1.373 ± 0.062 | 0.386 | 0.811 | nan | 0.750 | 0.994 | 8.4 |
| krr_bkmr | 1.387 ± 0.179 | 0.395 | 0.728 | nan | 1.000 | 1.000 | 0.3 |
| ols | 1.402 ± 0.168 | 0.378 | 0.943 | nan | 1.000 | 1.000 | 0.0 |
| lasso | 1.403 ± 0.170 | 0.378 | 0.943 | nan | 1.000 | 1.000 | 0.0 |
| elastic_net | 1.403 ± 0.171 | 0.378 | 0.943 | nan | 1.000 | 1.000 | 0.0 |
| qgcomp | 1.467 ± 0.205 | 0.324 | 0.971 | nan | 1.000 | 1.000 | 0.0 |
| wqs | 1.599 ± 0.230 | 0.199 | 0.667 | nan | 1.000 | 0.794 | 3.3 |

- deepmix_ens: RMSE improvement over best baseline (mlp): **+2.74%**  (1.110 → 1.080)
- deepmix_v3: RMSE improvement over best baseline (mlp): **+1.28%**  (1.110 → 1.096)

## Scenario: hard

Best method: **deepmix_ens** (RMSE=1.1212)  ✅ DeepMix wins

| Method | RMSE ± std | R² | F1 | Sens | Spec | AUROC-sel | Time (s) |
|--------|------------|----|----|------|------|-----------|----------|
| deepmix_ens ⭐ | 1.121 ± 0.027 | 0.663 | 0.831 | 0.944 | 0.857 | 0.897 | 42.2 |
| deepmix_v3 ⭐ | 1.125 ± 0.014 | 0.661 | 0.843 | 1.000 | 0.833 | 0.837 | 7.7 |
| xgboost | 1.138 ± 0.025 | 0.654 | 0.429 | 0.278 | 1.000 | 0.992 | 26.3 |
| mlp | 1.170 ± 0.031 | 0.635 | 0.970 | 0.944 | 1.000 | 1.000 | 1.3 |
| random_forest | 1.241 ± 0.023 | 0.585 | 0.357 | 0.222 | 1.000 | 1.000 | 0.6 |
| ft_transformer | 1.395 ± 0.045 | 0.475 | 0.819 | 1.000 | 0.810 | 0.992 | 6.2 |
| elastic_net | 1.450 ± 0.060 | 0.441 | 0.836 | 0.722 | 1.000 | 1.000 | 0.1 |
| lasso | 1.450 ± 0.060 | 0.441 | 0.836 | 0.722 | 1.000 | 1.000 | 0.0 |
| ols | 1.453 ± 0.066 | 0.439 | 0.836 | 0.722 | 1.000 | 1.000 | 0.0 |

- deepmix_ens: RMSE improvement over best baseline (xgboost): **+1.51%**  (1.138 → 1.121)
- deepmix_v3: RMSE improvement over best baseline (xgboost): **+1.17%**  (1.138 → 1.125)

## Scenario: highdim

Best method: **deepmix_ens** (RMSE=1.2793)  ✅ DeepMix wins

| Method | RMSE ± std | R² | F1 | Sens | Spec | AUROC-sel | Time (s) |
|--------|------------|----|----|------|------|-----------|----------|
| deepmix_ens ⭐ | 1.279 ± 0.120 | 0.578 | 0.756 | 1.000 | 0.905 | 0.943 | 28.2 |
| deepmix_v3 ⭐ | 1.324 ± 0.100 | 0.542 | 0.426 | 1.000 | 0.495 | 0.709 | 5.5 |
| xgboost | 1.365 ± 0.107 | 0.516 | 0.598 | 0.467 | 1.000 | 0.981 | 0.3 |
| mlp | 1.419 ± 0.079 | 0.473 | 1.000 | 1.000 | 1.000 | 1.000 | 0.5 |
| random_forest | 1.434 ± 0.170 | 0.475 | 0.714 | 0.600 | 1.000 | 0.996 | 0.3 |
| lasso | 1.582 ± 0.236 | 0.369 | 0.843 | 0.733 | 1.000 | 0.983 | 0.0 |
| elastic_net | 1.584 ± 0.239 | 0.367 | 0.843 | 0.733 | 1.000 | 0.985 | 0.1 |
| ols | 1.632 ± 0.254 | 0.329 | 0.843 | 0.733 | 1.000 | 0.994 | 0.0 |
| ft_transformer | 1.745 ± 0.080 | 0.200 | 0.677 | 0.933 | 0.867 | 0.968 | 2.5 |

- deepmix_ens: RMSE improvement over best baseline (xgboost): **+6.28%**  (1.365 → 1.279)
- deepmix_v3: RMSE improvement over best baseline (xgboost): **+3.02%**  (1.365 → 1.324)

## Scenario: sparse

Best method: **deepmix_v3** (RMSE=1.1000)  ✅ DeepMix wins

| Method | RMSE ± std | R² | F1 | Sens | Spec | AUROC-sel | Time (s) |
|--------|------------|----|----|------|------|-----------|----------|
| deepmix_v3 ⭐ | 1.100 ± 0.057 | 0.605 | 0.586 | 1.000 | 0.788 | 0.788 | 6.7 |
| deepmix_ens ⭐ | 1.103 ± 0.037 | 0.602 | 0.672 | 1.000 | 0.864 | 0.924 | 31.4 |
| xgboost | 1.120 ± 0.065 | 0.591 | 0.933 | 0.889 | 1.000 | 1.000 | 0.2 |
| random_forest | 1.155 ± 0.040 | 0.566 | 0.933 | 0.889 | 1.000 | 1.000 | 0.4 |
| mlp | 1.165 ± 0.038 | 0.556 | 1.000 | 1.000 | 1.000 | 1.000 | 1.2 |
| lasso | 1.387 ± 0.072 | 0.382 | 0.933 | 0.889 | 1.000 | 1.000 | 0.0 |
| elastic_net | 1.387 ± 0.072 | 0.382 | 0.933 | 0.889 | 1.000 | 1.000 | 0.1 |
| ols | 1.396 ± 0.067 | 0.373 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0 |
| ft_transformer | 1.454 ± 0.053 | 0.301 | 0.718 | 1.000 | 0.879 | 1.000 | 6.4 |

- deepmix_v3: RMSE improvement over best baseline (xgboost): **+1.82%**  (1.120 → 1.100)
- deepmix_ens: RMSE improvement over best baseline (xgboost): **+1.56%**  (1.120 → 1.103)

## Overall ranking (lower mean RMSE across scenarios = better)

| Method | Mean RMSE |
|--------|-----------|
| deepmix_ens ⭐ | 1.146 |
| deepmix_v3 ⭐ | 1.161 |
| xgboost | 1.185 |
| mlp | 1.216 |
| random_forest | 1.244 |
| krr_bkmr | 1.387 |
| lasso | 1.455 |
| elastic_net | 1.456 |
| qgcomp | 1.467 |
| ols | 1.471 |
| ft_transformer | 1.492 |
| wqs | 1.599 |