# DeepMix

DeepMix is a Python framework for environmental mixture analysis with four goals:

- better prediction for complex exposure mixtures
- easier interpretation (top exposures, interactions, dose-response)
- fair baseline comparison (`OLS`, `qgcomp`, `WQS`, `DeepMix`)
- beginner-friendly outputs (JSON + interactive HTML + comparison tables)

## 1) Install (2 steps)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
```

Check environment:

```bash
deepmix doctor
```

## 2) Fastest Start: Always 4-way compare (1 command)

This command always runs and compares:
`OLS`, `qgcomp`, `WQS`, `DeepMix`.

```bash
deepmix fit compare \
  --data data/processed/nhanes/2017-2018/demo_bmx_pbcd_tchol.csv \
  --outcome TCHOL_J__LBXTC \
  --exposures PBCD_J__LBXBPB PBCD_J__LBXBCD PBCD_J__LBXTHG \
  --confounders DEMO_J__RIDAGEYR DEMO_J__RIAGENDR BMX_J__BMXBMI \
  --missing-strategy median_impute \
  --out-dir reports/compare_nhanes
```

Outputs:

- `reports/compare_nhanes/compare_report.json`
- `reports/compare_nhanes/compare_report.html`
- `reports/compare_nhanes/core4_comparison.csv`
- `reports/compare_nhanes/core4_comparison.md`

## 3) Beginner one-command report

Use this when you want plain-language summary + interactive figures immediately.

```bash
deepmix fit beginner \
  --data data/processed/nhanes/2017-2018/demo_bmx_pbcd_tchol.csv \
  --outcome TCHOL_J__LBXTC \
  --exposures PBCD_J__LBXBPB PBCD_J__LBXBCD PBCD_J__LBXTHG \
  --confounders DEMO_J__RIDAGEYR DEMO_J__RIAGENDR BMX_J__BMXBMI \
  --missing-strategy median_impute \
  --out-dir reports/beginner_nhanes
```

Open:

- `reports/beginner_nhanes/deepmix_report.html`

## 4) NHANES data helpers

Get/download NHANES public files directly:

```bash
PYTHONPATH=src python -m deepmix data nhanes url --cycle 2017-2018 --file DEMO_J
PYTHONPATH=src python -m deepmix data nhanes download --cycle 2017-2018 --file DEMO_J
PYTHONPATH=src python -m deepmix data nhanes list-files --component Laboratory --cycle 2017-2018 --query PBC
```

Merge files by `SEQN`:

```bash
deepmix data nhanes merge \
  --cycle 2017-2018 \
  --files DEMO_J BMX_J PBCD_J TCHOL_J \
  --prefix \
  --out data/processed/nhanes/2017-2018/demo_bmx_pbcd_tchol.csv
```

## 5) NHANES core batch benchmark (28-case style)

Run fixed 4-way comparison across core scenario/panel/outcome cases:

```bash
deepmix eval nhanes-core-compare-batch \
  --base-dir reports/paper_eval/stage26_runs \
  --dataset-side train \
  --missing-strategy median_impute \
  --out-dir reports/nhanes_core_compare_batch
```

Main outputs:

- `batch_summary.json`
- `batch_case_summary.csv`
- `batch_model_metrics.csv`
- `batch_case_summary.md`
- `cases/<scenario>__<panel>__<outcome>/compare_report.html`
- `cases/<scenario>__<panel>__<outcome>/core4_comparison.csv`

## 6) Missing-data strategy dashboard

Compare generalization by missing-value strategy from multiple stage26 run folders:

```bash
deepmix eval nhanes-missing-sweep \
  --base-dir reports/paper_eval/stage26_runs \
  --out-dir reports/nhanes_missing_sweep_summary
```

Outputs:

- `nhanes_missing_sweep_summary.json`
- `nhanes_missing_sweep_dashboard.html` (interactive figure/table dashboard)

## 7) Advanced `fit gaussian` options

`deepmix fit gaussian` supports extra options for research runs:

- missing handling: `--missing-strategy complete_case|median_impute|median_indicator`
- SHAP: `--include-shap --deepmix-shap-method auto|gradient|kernel`
- permutation importance: `--importance-permutation`
- robustness: `--missing-robustness` and `--noise-robustness`
- optional R baselines: `--bkmr-baseline`, `--bqmr-proxy`, `--bqmr-bayes`

Generate interactive HTML from JSON:

```bash
deepmix report interactive \
  --input reports/nhanes_pbcd_to_tchol.json \
  --out reports/nhanes_pbcd_to_tchol_interactive.html \
  --title "DeepMix Interactive Report"
```

## 8) Development test

```bash
PYTHONPATH=src .venv/bin/pytest -q
```

## License

MIT (`LICENSE`)
