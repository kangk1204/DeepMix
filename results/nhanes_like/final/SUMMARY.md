# DeepMix NHANES-like Benchmark — Final Report

Methods compared: 12  |  Scenarios: 2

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

Best method: **deepmix_ens** (RMSE=1.1260)  ✅ DeepMix wins

| Method | RMSE ± std | R² | F1 | Sens | Spec | AUROC-sel | Time (s) |
|--------|------------|----|----|------|------|-----------|----------|
| deepmix_ens ⭐ | 1.126 ± 0.000 | 0.722 | 0.769 | nan | 0.857 | 0.893 | 41.0 |
| deepmix_v3 ⭐ | 1.149 ± 0.000 | 0.711 | 0.667 | nan | 0.571 | 0.881 | 6.5 |
| xgboost | 1.151 ± 0.023 | 0.667 | 0.500 | nan | 1.000 | 1.000 | 0.2 |
| mlp | 1.221 ± 0.000 | 0.673 | 0.909 | nan | 1.000 | 1.000 | 1.4 |
| random_forest | 1.248 ± 0.026 | 0.605 | 0.393 | nan | 1.000 | 1.000 | 0.4 |
| ft_transformer | 1.445 ± 0.000 | 0.543 | 0.923 | nan | 0.929 | 0.988 | 8.6 |
| elastic_net | 1.479 ± 0.053 | 0.452 | 0.855 | nan | 1.000 | 1.000 | 0.1 |
| lasso | 1.479 ± 0.053 | 0.452 | 0.855 | nan | 1.000 | 1.000 | 0.0 |
| ols | 1.486 ± 0.059 | 0.448 | 0.855 | nan | 1.000 | 1.000 | 0.0 |
| krr_bkmr | 1.527 ± 0.025 | 0.414 | 0.650 | nan | 1.000 | 0.916 | 0.4 |
| qgcomp | 1.534 ± 0.076 | 0.411 | 0.855 | nan | 1.000 | 1.000 | 0.0 |
| wqs | 1.664 ± 0.023 | 0.298 | 0.500 | nan | 1.000 | 0.733 | 3.0 |

- deepmix_ens: RMSE improvement over best baseline (xgboost): **+2.13%**  (1.151 → 1.126)
- deepmix_v3: RMSE improvement over best baseline (xgboost): **+0.13%**  (1.151 → 1.149)

## Overall ranking (lower mean RMSE across scenarios = better)

| Method | Mean RMSE |
|--------|-----------|
| deepmix_ens ⭐ | 1.103 |
| deepmix_v3 ⭐ | 1.122 |
| xgboost | 1.134 |
| mlp | 1.165 |
| random_forest | 1.196 |
| ft_transformer | 1.409 |
| elastic_net | 1.441 |
| lasso | 1.441 |
| ols | 1.444 |
| krr_bkmr | 1.457 |
| qgcomp | 1.501 |
| wqs | 1.632 |