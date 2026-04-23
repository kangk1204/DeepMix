# DeepMix Full Benchmark — Final Report

Methods compared per dataset: up to 7  |  Datasets: 11

## nhanes_like / easy

| # | Method | RMSE ± std | R² | AUROC-sel | F1-sel | Time (s) |
|--:|--------|-----------:|---:|----------:|-------:|---------:|
| 1 | tabpfn | 0.993 ± 0.000 | +0.651 | 1.000 | 0.400 | 4.2 |
| 2 | deepmix_icl | 0.995 ± 0.000 | +0.650 | 0.875 | 0.857 | 13.9 |
| 3 | catboost | 1.052 ± 0.000 | +0.608 | 1.000 | 1.000 | 0.4 |
| 4 | deepmix_ens ⭐ | 1.067 ± 0.000 | +0.597 | 1.000 | 0.889 | 33.5 |
| 5 | xgboost | 1.081 ± 0.000 | +0.587 | 1.000 | 1.000 | 0.3 |
| 6 | mlp | 1.112 ± 0.000 | +0.562 | 1.000 | 1.000 | 1.4 |
| 7 | lasso | 1.294 ± 0.000 | +0.408 | 1.000 | 0.857 | 0.1 |

## nhanes_like / hard

| # | Method | RMSE ± std | R² | AUROC-sel | F1-sel | Time (s) |
|--:|--------|-----------:|---:|----------:|-------:|---------:|
| 1 | deepmix_icl | 1.044 ± 0.000 | +0.761 | 0.911 | 0.909 | 14.5 |
| 2 | tabpfn | 1.056 ± 0.000 | +0.756 | 1.000 | 0.500 | 7.6 |
| 3 | catboost | 1.122 ± 0.000 | +0.724 | 1.000 | 0.909 | 0.4 |
| 4 | deepmix_ens ⭐ | 1.165 ± 0.000 | +0.703 | 0.798 | 0.714 | 34.6 |
| 5 | xgboost | 1.173 ± 0.000 | +0.699 | 1.000 | 0.500 | 0.1 |
| 6 | mlp | 1.174 ± 0.000 | +0.698 | 1.000 | 0.909 | 1.0 |
| 7 | lasso | 1.533 ± 0.000 | +0.485 | 1.000 | 0.800 | 0.0 |

## nhanes_like / highdim

| # | Method | RMSE ± std | R² | AUROC-sel | F1-sel | Time (s) |
|--:|--------|-----------:|---:|----------:|-------:|---------:|
| 1 | tabpfn | 1.144 ± 0.000 | +0.644 | 1.000 | 0.750 | 12.5 |
| 2 | deepmix_icl | 1.170 ± 0.000 | +0.628 | 0.989 | 0.800 | 13.5 |
| 3 | catboost | 1.307 ± 0.000 | +0.536 | 1.000 | 0.571 | 0.4 |
| 4 | deepmix_ens ⭐ | 1.347 ± 0.000 | +0.508 | 1.000 | 0.769 | 27.7 |
| 5 | xgboost | 1.419 ± 0.000 | +0.454 | 1.000 | 0.333 | 0.2 |
| 6 | mlp | 1.434 ± 0.000 | +0.442 | 1.000 | 1.000 | 0.4 |
| 7 | lasso | 1.513 ± 0.000 | +0.378 | 1.000 | 0.889 | 0.0 |

## nhanes_like / sparse

| # | Method | RMSE ± std | R² | AUROC-sel | F1-sel | Time (s) |
|--:|--------|-----------:|---:|----------:|-------:|---------:|
| 1 | tabpfn | 1.073 ± 0.000 | +0.614 | 1.000 | 0.800 | 10.8 |
| 2 | deepmix_icl | 1.074 ± 0.000 | +0.613 | 1.000 | 0.857 | 14.5 |
| 3 | deepmix_ens ⭐ | 1.144 ± 0.000 | +0.561 | 0.909 | 0.667 | 29.1 |
| 4 | catboost | 1.164 ± 0.000 | +0.545 | 1.000 | 1.000 | 0.4 |
| 5 | xgboost | 1.208 ± 0.000 | +0.511 | 1.000 | 1.000 | 0.2 |
| 6 | mlp | 1.210 ± 0.000 | +0.509 | 1.000 | 1.000 | 0.9 |
| 7 | lasso | 1.416 ± 0.000 | +0.328 | 1.000 | 1.000 | 0.0 |

## nhanes_real / bmi

| # | Method | RMSE ± std | R² | AUROC-sel | F1-sel | Time (s) |
|--:|--------|-----------:|---:|----------:|-------:|---------:|
| 1 | tabpfn | 6.887 ± 0.000 | +0.160 | nan | nan | 6.1 |
| 2 | deepmix_icl | 6.895 ± 0.000 | +0.158 | nan | nan | 33.2 |
| 3 | catboost | 6.945 ± 0.000 | +0.146 | nan | nan | 0.4 |
| 4 | deepmix_ens ⭐ | 6.979 ± 0.000 | +0.137 | nan | nan | 75.1 |
| 5 | xgboost | 7.004 ± 0.000 | +0.131 | nan | nan | 0.1 |
| 6 | mlp | 7.041 ± 0.000 | +0.122 | nan | nan | 4.0 |
| 7 | lasso | 7.244 ± 0.000 | +0.071 | nan | nan | 0.0 |

## nhanes_real / cholesterol

| # | Method | RMSE ± std | R² | AUROC-sel | F1-sel | Time (s) |
|--:|--------|-----------:|---:|----------:|-------:|---------:|
| 1 | deepmix_icl | 37.683 ± 0.000 | +0.136 | nan | nan | 31.4 |
| 2 | deepmix_ens ⭐ | 37.757 ± 0.000 | +0.132 | nan | nan | 66.4 |
| 3 | tabpfn | 37.759 ± 0.000 | +0.132 | nan | nan | 5.8 |
| 4 | catboost | 37.874 ± 0.000 | +0.127 | nan | nan | 0.4 |
| 5 | mlp | 37.958 ± 0.000 | +0.123 | nan | nan | 4.1 |
| 6 | xgboost | 38.532 ± 0.000 | +0.096 | nan | nan | 0.1 |
| 7 | lasso | 39.327 ± 0.000 | +0.058 | nan | nan | 0.0 |

## nhanes_real / hba1c

| # | Method | RMSE ± std | R² | AUROC-sel | F1-sel | Time (s) |
|--:|--------|-----------:|---:|----------:|-------:|---------:|
| 1 | deepmix_icl | 0.917 ± 0.000 | +0.167 | nan | nan | 32.9 |
| 2 | tabpfn | 0.919 ± 0.000 | +0.164 | nan | nan | 6.0 |
| 3 | deepmix_ens ⭐ | 0.928 ± 0.000 | +0.147 | nan | nan | 60.6 |
| 4 | lasso | 0.935 ± 0.000 | +0.134 | nan | nan | 0.0 |
| 5 | mlp | 0.944 ± 0.000 | +0.118 | nan | nan | 3.8 |
| 6 | catboost | 0.949 ± 0.000 | +0.108 | nan | nan | 0.4 |
| 7 | xgboost | 0.977 ± 0.000 | +0.056 | nan | nan | 0.1 |

## tabular / abalone

| # | Method | RMSE ± std | R² | AUROC-sel | F1-sel | Time (s) |
|--:|--------|-----------:|---:|----------:|-------:|---------:|
| 1 | tabpfn | 2.013 ± 0.000 | +0.580 | nan | nan | 4.7 |
| 2 | deepmix_icl | 2.032 ± 0.000 | +0.572 | nan | nan | 19.9 |
| 3 | mlp | 2.075 ± 0.000 | +0.554 | nan | nan | 2.2 |
| 4 | deepmix_ens ⭐ | 2.085 ± 0.000 | +0.549 | nan | nan | 61.8 |
| 5 | catboost | 2.136 ± 0.000 | +0.527 | nan | nan | 0.3 |
| 6 | lasso | 2.167 ± 0.000 | +0.513 | nan | nan | 0.0 |
| 7 | xgboost | 2.216 ± 0.000 | +0.491 | nan | nan | 0.1 |

## tabular / california_housing

| # | Method | RMSE ± std | R² | AUROC-sel | F1-sel | Time (s) |
|--:|--------|-----------:|---:|----------:|-------:|---------:|
| 1 | deepmix_icl | 0.406 ± 0.000 | +0.880 | nan | nan | 86.3 |
| 2 | tabpfn | 0.414 ± 0.000 | +0.875 | nan | nan | 12.8 |
| 3 | xgboost | 0.443 ± 0.000 | +0.857 | nan | nan | 0.2 |
| 4 | catboost | 0.459 ± 0.000 | +0.847 | nan | nan | 0.5 |
| 5 | deepmix_ens ⭐ | 0.499 ± 0.000 | +0.819 | nan | nan | 273.5 |
| 6 | mlp | 0.499 ± 0.000 | +0.818 | nan | nan | 11.5 |
| 7 | lasso | 0.707 ± 0.000 | +0.635 | nan | nan | 1.0 |

## tabular / diabetes

| # | Method | RMSE ± std | R² | AUROC-sel | F1-sel | Time (s) |
|--:|--------|-----------:|---:|----------:|-------:|---------:|
| 1 | tabpfn | 53.159 ± 0.000 | +0.524 | nan | nan | 1.4 |
| 2 | lasso | 53.162 ± 0.000 | +0.524 | nan | nan | 0.0 |
| 3 | deepmix_icl | 53.758 ± 0.000 | +0.514 | nan | nan | 13.0 |
| 4 | mlp | 55.539 ± 0.000 | +0.481 | nan | nan | 0.3 |
| 5 | deepmix_ens ⭐ | 56.648 ± 0.000 | +0.460 | nan | nan | 34.3 |
| 6 | catboost | 57.652 ± 0.000 | +0.441 | nan | nan | 0.2 |
| 7 | xgboost | 59.017 ± 0.000 | +0.414 | nan | nan | 0.1 |

## tabular / wine_quality_red

| # | Method | RMSE ± std | R² | AUROC-sel | F1-sel | Time (s) |
|--:|--------|-----------:|---:|----------:|-------:|---------:|
| 1 | xgboost | 0.576 ± 0.000 | +0.519 | nan | nan | 0.1 |
| 2 | catboost | 0.593 ± 0.000 | +0.489 | nan | nan | 0.3 |
| 3 | tabpfn | 0.620 ± 0.000 | +0.442 | nan | nan | 3.1 |
| 4 | deepmix_icl | 0.630 ± 0.000 | +0.424 | nan | nan | 14.2 |
| 5 | deepmix_ens ⭐ | 0.644 ± 0.000 | +0.399 | nan | nan | 39.4 |
| 6 | mlp | 0.659 ± 0.000 | +0.370 | nan | nan | 0.8 |
| 7 | lasso | 0.668 ± 0.000 | +0.352 | nan | nan | 0.0 |

## Overall rank-aggregate across all datasets

Lower mean rank = better predictive performance overall.

| Method | Mean rank | #Wins | Datasets evaluated |
|--------|----------:|------:|-------------------:|
| tabpfn | 1.64 | 6 | 11 |
| deepmix_icl | 1.91 | 4 | 11 |
| catboost | 3.91 | 0 | 11 |
| deepmix_ens ⭐ | 3.91 | 0 | 11 |
| xgboost | 5.09 | 1 | 11 |
| mlp | 5.36 | 0 | 11 |
| lasso | 6.18 | 0 | 11 |