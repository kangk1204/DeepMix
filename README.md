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
