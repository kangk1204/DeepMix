# Project Context

## Research question
Retrofit this existing DeepMix repository with an autonomous research loop that first audits the current analysis pipeline end-to-end, then improves the weakest validated components, and lands a defensible manuscript package for a methods paper on DeepMix-ICL for environmental exposure mixture analysis.

Original user seed:

> 현재 분석 파이프라인 구축한것을 상세히 파악 후 개선, 논문작성 진행

Working paper question:

Can the current DeepMix-ICL codebase support a publication-ready methods narrative in which DeepMix-ICL delivers TabPFN-class predictive performance while providing a stronger integrated environmental-mixture interpretation stack, with all claims synchronized to verified benchmark, recovery-study, and case-study artifacts?

## Project mode
Brownfield repo retrofit

## Input mode
Existing repo retrofit

## Domain
Environmental mixture analysis, environmental epidemiology, interpretable tabular ML, and methods-paper writing

## Data
- Path(s): `/home/keunsoo/projects/09_DeepMixAutoencoder/deepmix/benchmark/nhanes_like.py`
  Size / shape: code-defined synthetic generator; scenario-dependent `n`, `p`, `q`
  Format: Python simulator, deterministic under seed
  Provenance: in-repo synthetic benchmark generator
  Known issues: claims depend on simulator realism; linear-ish ground truth can advantage linear selectors

- Path(s): `/home/keunsoo/projects/09_DeepMixAutoencoder/deepmix/benchmark/tabular_datasets.py`
  Size / shape: code-defined loaders/splits for public tabular benchmarks
  Format: Python loader logic
  Provenance: public tabular benchmark datasets assembled through code
  Known issues: source-specific preprocessing and split policy must be audited before final manuscript wording

- Path(s): `/home/keunsoo/projects/07_DeepMix/data/nhanes_raw`
  Size / shape: multi-cycle NHANES XPT tree under `raw/nhanes/<cycle>/*.XPT`
  Format: CDC XPT files
  Provenance: public NHANES raw data
  Known issues: real-NHANES claims must remain observational; cycle-specific LOD handling must be documented; survey-weight usage must be explicit

- Path(s): `/home/keunsoo/projects/09_DeepMixAutoencoder/data/nhanes_extra/2015-2016/PHTHTE_I.XPT`
  Size / shape: single extra NHANES XPT file currently present in repo-local data area
  Format: CDC XPT
  Provenance: public NHANES raw data
  Known issues: appears ancillary; not clearly wired into the main pipeline yet

## Prior work the user flagged as relevant
The user did not explicitly name outside papers in the request. Bootstrap from the repo's active comparison set and manuscript narrative:

- TabPFN: predictor backbone and main performance comparator
- BKMR / BKMR-R: classical nonlinear mixture baseline and interaction/psi comparator
- qgcomp / qgcomp-R: classical mixture-effect comparator
- WQS / gWQS: classical weighted mixture baseline
- Super Learner, CatBoost, BART, FT-Transformer, MLP, Random Forest, XGBoost, LightGBM: modern tabular comparators

## Existing project shape (if brownfield)
- Repo root: `/home/keunsoo/projects/09_DeepMixAutoencoder`
- Core package: `/home/keunsoo/projects/09_DeepMixAutoencoder/deepmix`
- Main benchmark runner: `/home/keunsoo/projects/09_DeepMixAutoencoder/scripts/run_full_benchmark.py`
- NHANES-like benchmark: `/home/keunsoo/projects/09_DeepMixAutoencoder/scripts/run_nhanes_like_v3.py`
- Classical simulation suite: `/home/keunsoo/projects/09_DeepMixAutoencoder/scripts/run_simulation.py`
- Real NHANES runner: `/home/keunsoo/projects/09_DeepMixAutoencoder/scripts/run_nhanes.py`
- Truth-recovery study: `/home/keunsoo/projects/09_DeepMixAutoencoder/scripts/truth_recovery.py`
- Interaction-recovery study: `/home/keunsoo/projects/09_DeepMixAutoencoder/scripts/interaction_recovery.py`
- Semi-synthetic NHANES study: `/home/keunsoo/projects/09_DeepMixAutoencoder/scripts/semi_synthetic_nhanes.py`
- Benchmark summarization/statistics: `/home/keunsoo/projects/09_DeepMixAutoencoder/scripts/{summarize_full_bench.py,paired_stats.py,biostat_stats.py,publication_tables.py,generate_final_report.py}`
- Current manuscript outline: `/home/keunsoo/projects/09_DeepMixAutoencoder/results/METHODS_PAPER_OUTLINE.md`
- Current benchmark narrative: `/home/keunsoo/projects/09_DeepMixAutoencoder/results/SOTA_REPORT_V9_FINAL.md`
- No dedicated root `manuscript/` directory exists yet; manuscript package should initially live under `outputs/manuscript/`

## Existing paper (if improvement/rebuttal/extension mode)
Path: `/home/keunsoo/projects/09_DeepMixAutoencoder/results/METHODS_PAPER_OUTLINE.md`

Summary:
The current outline frames DeepMix-ICL as a methods pipeline that layers interpretability and uncertainty tooling on top of a TabPFN-based predictor. It already sketches the benchmark axis, psi recovery, interaction recovery, ablation, and NHANES case study, and it correctly narrows novelty to integration rather than pure prediction. However, the outline still marks some sections as incomplete, especially ablation completeness, figure generation, and NHANES case-study narrative.

## Current canonical evidence (if any)
- `/home/keunsoo/projects/09_DeepMixAutoencoder/results/full_bench_v9/results.json`
  Current authoritative benchmark data: 32 methods x 20 datasets x 3 seeds

- `/home/keunsoo/projects/09_DeepMixAutoencoder/results/full_bench_v9/paired_stats.json`
  Current paired Wilcoxon and summary statistics backing benchmark-comparison claims

- `/home/keunsoo/projects/09_DeepMixAutoencoder/results/full_bench_v9/biostat_stats.json`
  Current Nemenyi, bootstrap rank CI, and per-dataset paired inference backing rigorous benchmark claims

- `/home/keunsoo/projects/09_DeepMixAutoencoder/results/full_bench_v9/PUBLICATION_TABLE_1_ranking.{md,tex}`
  Derived manuscript tables for overall ranking; should be regenerated from v9 JSON if numbers change

- `/home/keunsoo/projects/09_DeepMixAutoencoder/results/full_bench_v9/PUBLICATION_TABLE_2_envtox.{md,tex}`
  Derived manuscript tables for env-tox head-to-head comparisons

- `/home/keunsoo/projects/09_DeepMixAutoencoder/results/full_bench_v9/PUBLICATION_TABLE_3_per_dataset.{md,tex}`
  Derived manuscript tables for per-dataset benchmark reporting

- `/home/keunsoo/projects/09_DeepMixAutoencoder/results/truth_recovery/truth_recovery_psi.json`
  Current authoritative psi recovery evidence

- `/home/keunsoo/projects/09_DeepMixAutoencoder/results/interaction_recovery/interaction_recovery.json`
  Current authoritative interaction-recovery evidence

- `/home/keunsoo/projects/09_DeepMixAutoencoder/results/semi_synthetic_v2/results.json`
  Current authoritative semi-synthetic NHANES evidence

- `/home/keunsoo/projects/09_DeepMixAutoencoder/results/SOTA_REPORT_V9_FINAL.md`
  Narrative summary only; not authoritative if it disagrees with the JSON artifacts above

Known bootstrap inconsistency:

- `results/SOTA_REPORT_V9_FINAL.md` still contains old `full_bench_v6` reproduction commands and a copied Nemenyi sentence that references `N=17`, while the report header and canonical v9 artifacts describe a 20-dataset benchmark. Future loops must treat this as a stale-claim risk and repair it before using the report in a manuscript package.

## Hard constraints
- Preserve the central claim boundary: DeepMix-ICL is an integrated methods pipeline, not a new predictor that supersedes TabPFN.
- Prefer the final paper framing “TabPFN-class / TabPFN-level prediction plus a stronger integrated interpretation stack”; do not escalate to raw predictor-superiority language without fresh direct evidence.
- Preserve baseline honesty: Python `bkmr`, `wqs`, `qgcomp`, and `bart` implementations are surrogates/approximations unless canonical R bridges are explicitly used and verified.
- Do not claim causal effects from NHANES analyses.
- Do not promote exploratory outputs to canonical evidence without clean regeneration and sanity checks.
- No fabricated citations, no unsupported numbers, no stale copy-forward prose.
- Prefer existing project patterns and code paths; do not add new dependencies unless clearly necessary.
- Keep loop-local exploratory artifacts under `outputs/`; edit real project files in place only when the change belongs in the project.

## Budget ceiling
- Wall-clock: 24 hours total agent work before landing mode
- Token / compute: prefer targeted reruns; at most one full canonical benchmark refresh plus targeted supporting analyses unless current artifacts are invalid
- Max iterations before pivot trigger: 3 consecutive non-improving iterations

## Target venue / tier (optional)
Methods-paper standard with honest preprint readiness first. Candidate venues already suggested in repo narrative: Nature Methods, Bioinformatics, or Environmental Health Perspectives; final venue wording must wait until the manuscript package and evidence quality are aligned.

## Domain-specific pitfalls to watch
- Baselines must be strong and recent
- Every non-trivial methods claim needs an ablation
- Multiple seeds and variance reporting are core, not optional
- Hyperparameter tuning on the test set is disqualifying
- Pre-specified vs post-hoc analyses must be distinguished honestly
- Sensitivity analyses are expected for key modeling choices
- Observational NHANES associations are not causal effects
- Real-data preprocessing choices such as LOD handling and survey-weight usage must be explicit
- Manuscript-facing numbers must trace to named canonical artifacts, not copied markdown prose

## Addenda from the loop
(The loop may append here. Original bootstrap content above this line is never edited.)

- Iteration 1 audit update — 2026-04-24:
  - Canonical benchmark artifact map is now frozen to `results/full_bench_v9/{results.json,paired_stats.json,biostat_stats.json}` plus the derived publication tables in the same directory.
  - `results/SOTA_REPORT_V9_FINAL.md` has been regenerated from the current v9 paired/biostat outputs; the old copied `full_bench_v6` reproduction commands and `N=17` Nemenyi sentence were confirmed stale and removed.
  - Remaining paper-blocking gaps are now outside the benchmark-version sync path: missing ablation completeness, incomplete NHANES case-study packaging, and the absence of a refreshed manuscript package under `outputs/manuscript/`.
- Iteration 1 strategic framing update — 2026-04-24:
  - The preferred landing claim is no longer “best predictor overall,” but “TabPFN-class predictive performance with a stronger integrated interpretation stack.”
  - The current v9 benchmark supports “not statistically distinguishable from TabPFN at the present benchmark scale” more cleanly than any claim that DeepMix-ICL beats TabPFN overall.
  - To justify “superior” or “stronger” interpretability, the manuscript must point to direct artifact evidence: trained-gate outputs, BH-FDR selection artifacts, dose-response and publication-report assets, psi recovery, interaction recovery, and any minimal ablations that show predictive retention while those interpretation modules are added.
- Iteration 1 gap-triage update — 2026-04-24:
  - The ablation evidence is still incomplete in the current repo state: `results/ablation/` contains only `run.log`, and that file shows a single `hard` scenario at `seed=0` with `A0`–`A3` only, not a complete reproducible `A0`–`A5` artifact.
  - The manuscript package is not started yet in the working tree: `outputs/manuscript/` still contains only `.gitkeep`.
  - The NHANES case-study package is also incomplete: `results/nhanes/` currently contains legacy PNG outputs plus an empty `run.log`, while `results/real_nhanes/` is empty, so exact manuscript-facing provenance is still missing.
  - As a result, the next loop should treat the remaining work as a narrow three-way choice: run the smallest defensible ablation refresh, build a provenance-stamped NHANES/manuscript package, or explicitly narrow the manuscript claims so those missing assets are no longer implied.
- Interpretability benchmark package update — 2026-04-26:
  - New reproducible support artifact: `results/interpretability_benchmark/` generated by `scripts/interpretability_benchmark.py`.
  - The package summarizes active-feature recovery from `results/full_bench_v10_precision/results.json`, psi recovery from `results/truth_recovery/truth_recovery_psi.json`, interaction recovery from `results/interaction_recovery/interaction_recovery.json`, and deterministic synthetic smoke rows for the full metric layer.
  - The strongest evidence for the paper angle is active-recovery fidelity (DeepMix-ICL F1 0.850 ± 0.152, AUROC-selection 0.971 ± 0.053 across 70 NHANES-like tasks) plus high interaction ranking AUROC (0.970 ± 0.028 across 4 recovery tasks).
  - The main limitation exposed by the same artifact is psi uncertainty calibration: DeepMix-ICL 95% CI coverage is 0.333 across 12 psi-recovery rows, so the manuscript must not frame psi CI calibration as a current strength without a fix or rerun.
