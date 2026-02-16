# DeepMix

DeepMix is a Python framework for environmental mixture analysis.
It is designed for researchers who want:

- strong predictive performance on complex mixtures
- interpretable outputs (top exposures, interactions, dose-response)
- automatic baseline comparison (`OLS`, `qgcomp`, `WQS`, `DeepMix`)
- interactive reports that are easy to share

## Quick Start (Works on macOS, Linux, Windows)

### 0) Prerequisites

- Python `3.10` or newer (`3.12` recommended)
- `git`

Check Python:

```bash
python --version
```

### 1) Clone

```bash
git clone https://github.com/kangk1204/DeepMix.git
cd DeepMix
```

### 2) Create virtual environment and install

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[all]"
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[all]"
```

Windows CMD:

```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[all]"
```

### 3) Verify environment

```bash
python -m deepmix doctor
```

If `deepmix` command is not found, always use `python -m deepmix ...`.

### 4) Install official R baselines (qgcomp, gWQS, bkmr)

For paper-grade baseline comparison, run:

```bash
python -m deepmix doctor --install-r-baselines --r-libs-user ~/.deepmix_r_lib
python -m deepmix doctor --r-libs-user ~/.deepmix_r_lib
```

The second command should show `OK` for `qgcomp`, `gWQS`, and `bkmr`.
DeepMix will auto-detect `~/.deepmix_r_lib` for official R baseline runs.

## Fast sanity check (no dataset required)

```bash
python -m deepmix poc s1 --out reports/poc_s1.json
```

## Fastest real analysis (always 4-way compare)

This command always runs and compares:
`OLS`, `qgcomp`, `WQS`, `DeepMix`.

```bash
python -m deepmix fit compare \
  --data data/processed/nhanes/2017-2018/demo_bmx_pbcd_tchol.csv \
  --outcome TCHOL_J__LBXTC \
  --exposures PBCD_J__LBXBPB PBCD_J__LBXBCD PBCD_J__LBXTHG \
  --confounders DEMO_J__RIDAGEYR DEMO_J__RIAGENDR BMX_J__BMXBMI \
  --missing-strategy median_impute \
  --out-dir reports/compare_nhanes
```

To use official R baselines instead of simplified baselines:

```bash
python -m deepmix fit compare \
  --data data/processed/nhanes/2017-2018/demo_bmx_pbcd_tchol.csv \
  --outcome TCHOL_J__LBXTC \
  --exposures PBCD_J__LBXBPB PBCD_J__LBXBCD PBCD_J__LBXTHG \
  --confounders DEMO_J__RIDAGEYR DEMO_J__RIAGENDR BMX_J__BMXBMI \
  --missing-strategy median_impute \
  --official-baselines \
  --official-rscript-bin Rscript \
  --out-dir reports/compare_nhanes_official
```

For stronger EMT generalization (recommended for paper runs), add:

```bash
python -m deepmix fit gaussian \
  --data data/processed/nhanes/2017-2018/demo_bmx_pbcd_tchol.csv \
  --outcome TCHOL_J__LBXTC \
  --exposures PBCD_J__LBXBPB PBCD_J__LBXBCD PBCD_J__LBXTHG \
  --confounders DEMO_J__RIDAGEYR DEMO_J__RIAGENDR BMX_J__BMXBMI \
  --model-arch emt --fit-preset hd_cpu --auto-hd \
  --emt-drop-path-rate 0.05 \
  --emt-layer-scale-init 0.15 \
  --deepmix-ema-decay 0.997 \
  --qgcomp-backend official_r \
  --wqs-backend official_r \
  --out reports/compare_nhanes_emt_v2.json
```

For paper-grade official comparison with strict leakage guard and DeepMix 1/2/3 strategy:

```bash
python -m deepmix fit gaussian \
  --data data/processed/nhanes/2017-2018/demo_bmx_pbcd_tchol.csv \
  --outcome TCHOL_J__LBXTC \
  --exposures PBCD_J__LBXBPB PBCD_J__LBXBCD PBCD_J__LBXTHG \
  --confounders DEMO_J__RIDAGEYR DEMO_J__RIAGENDR BMX_J__BMXBMI \
  --entity-id-col SEQN \
  --strict-no-leakage \
  --qgcomp-backend official_r \
  --wqs-backend official_r \
  --bkmr-baseline \
  --model-arch emt --fit-preset hd_cpu --auto-hd \
  --deepmix-ensemble-members 3 \
  --deepmix-model-soup \
  --stacking-enable \
  --stacking-folds 5 \
  --external-pretrain-paths data/processed/nhanes/2015-2016/demo_bmx_pbcd_tchol.csv \
  --pretrain-epochs 80 \
  --out reports/paper_strict_compare.json
```

Notes:

- `--strict-no-leakage` + `--external-pretrain-paths` requires `--entity-id-col`
- external pretraining files must contain the same outcome/exposure/confounder columns
- report `metrics` includes optional `deepmix_ensemble`, `deepmix_soup`, `deepmix_stacked` when enabled

Outputs:

- `reports/compare_nhanes/compare_report.json`
- `reports/compare_nhanes/compare_report.html`
- `reports/compare_nhanes/core4_comparison.csv`
- `reports/compare_nhanes/core4_comparison.md`

## Beginner one-command report

```bash
python -m deepmix fit beginner \
  --data data/processed/nhanes/2017-2018/demo_bmx_pbcd_tchol.csv \
  --outcome TCHOL_J__LBXTC \
  --exposures PBCD_J__LBXBPB PBCD_J__LBXBCD PBCD_J__LBXTHG \
  --confounders DEMO_J__RIDAGEYR DEMO_J__RIAGENDR BMX_J__BMXBMI \
  --missing-strategy median_impute \
  --out-dir reports/beginner_nhanes
```

Open:

- `reports/beginner_nhanes/deepmix_report.html`

## NHANES download and merge

Print URL:

```bash
python -m deepmix data nhanes url --cycle 2017-2018 --file DEMO_J
```

Download one file:

```bash
python -m deepmix data nhanes download --cycle 2017-2018 --file DEMO_J
```

List NHANES files:

```bash
python -m deepmix data nhanes list-files --component Laboratory --cycle 2017-2018 --query PBC
```

Merge by `SEQN`:

```bash
python -m deepmix data nhanes merge \
  --cycle 2017-2018 \
  --files DEMO_J BMX_J PBCD_J TCHOL_J \
  --prefix \
  --out data/processed/nhanes/2017-2018/demo_bmx_pbcd_tchol.csv
```

## NHANES core batch benchmark

```bash
python -m deepmix eval nhanes-core-compare-batch \
  --base-dir reports/paper_eval/stage26_runs \
  --dataset-side train \
  --missing-strategy median_impute \
  --out-dir reports/nhanes_core_compare_batch
```

## Unified simulation benchmark (LM/LMI/NM/NMI)

This runner follows the four-scenario taxonomy commonly used in recent mixture-method comparisons:

- `LM` (linear main effects)
- `LMI` (linear + interactions)
- `NM` (nonlinear main effects)
- `NMI` (nonlinear + interactions)

It reports five metric families in one output:

- variable selection (`sensitivity`, `specificity`, `fdr`)
- joint mixture effect (`bias`, `rmse`, `ci95_coverage`, `reject_zero_rate`)
- exposure-response surface recovery (`intercept`, `slope`, `r2`)
- prediction (`mse`, `r2`)
- computation (`train_time_sec`)

```bash
python -m deepmix eval mixture-benchmark \
  --scenarios LM LMI NM NMI \
  --n-values 100 250 500 \
  --p-values 5 10 20 \
  --rho-values 0.3 0.75 \
  --replications 20 \
  --deepmix-arch emt \
  --deepmix-device mps \
  --include-bkmr \
  --out reports/mixture_benchmark/benchmark_report.json
```

Use `--counteracting-effects` to stress-test bidirectional/canceling mixtures (a known WQS failure regime).

## Paper-oriented full benchmark profile

Runs unified simulation + Type I simulation + scalability in one command.

For stable R official baselines on macOS, install and use an isolated library first:

```bash
python -m deepmix doctor --install-r-baselines --r-libs-user ~/.deepmix_r_lib
```

Then run:

```bash
R_LIBS_USER=~/.deepmix_r_lib R_LIBS_SITE='' python -m deepmix eval full-benchmark-profile \
  --out-dir reports/full_benchmark_profile/paper_run \
  --unified-replications 1 \
  --unified-scenarios LM LMI NM NMI \
  --unified-n-values 100 250 \
  --unified-p-values 5 10 \
  --unified-rho-values 0.3 0.75 \
  --unified-deepmix-epochs 40 \
  --qgcomp-backend official_r \
  --wqs-backend official_r \
  --include-bkmr \
  --bkmr-iter 120 \
  --bkmr-train-max-n 250 \
  --include-elastic-net \
  --include-super-learner \
  --type1-replications 30 \
  --scalability-seeds 1
```

## Missing-data strategy dashboard

```bash
python -m deepmix eval nhanes-missing-sweep \
  --base-dir reports/paper_eval/stage26_runs \
  --out-dir reports/nhanes_missing_sweep_summary
```

Main output:

- `reports/nhanes_missing_sweep_summary/nhanes_missing_sweep_dashboard.html`

## Troubleshooting

`ModuleNotFoundError` or command not found:

```bash
python -m pip install -e ".[all]"
python -m deepmix doctor
```

macOS/Homebrew `externally-managed-environment`:

- Use virtual environment only (`python -m venv .venv`)
- Do not install into system Python

Windows PowerShell execution policy error:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## Development test

```bash
PYTHONPATH=src .venv/bin/pytest -q
```

## License

MIT (`LICENSE`)
