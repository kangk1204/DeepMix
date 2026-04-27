# Lab Notebook

## Bootstrap entry — 2026-04-24

### Hypothesis tested
The repository already contains enough benchmark, recovery-study, and manuscript scaffolding to support an autonomous retrofit, but it likely has stale narrative artifacts that must be reconciled before paper writing.

### Methods used this iteration
- Audited repository layout, scripts, configs, data paths, result artifacts, and manuscript-facing markdown
- Identified benchmark execution path and current canonical artifact candidates
- Mapped the brownfield repo into an autonomous research-loop scaffold

### Key results
- Canonical benchmark evidence currently appears to live under `results/full_bench_v9/`
- Auxiliary claim-authoritative evidence exists for psi recovery, interaction recovery, and semi-synthetic NHANES
- `results/SOTA_REPORT_V9_FINAL.md` contains stale copied references to older benchmark versions and must not outrank the current JSON artifacts
- No dedicated real-tree manuscript directory exists yet; `outputs/manuscript/` should be used first

### Integrity checklist
- No peeking: PASS
- No silent multiple testing: N/A, bootstrap audit only
- No cherry-picked baseline: PASS, bootstrap audit only
- No unjustified outlier removal: N/A, bootstrap audit only
- No asymmetric tuning: N/A, bootstrap audit only
- No leakage: PASS, no new experiment run
- No scope creep in claims: PASS
- No fabricated citations or data: PASS
- No stale copy-forward numbers from older benchmark versions: FAIL, existing repo narrative still contains stale copied lines and is the first repair target
- No surrogate-to-canonical label slippage: PASS, bootstrap review found explicit surrogate labeling in core repo docs; future manuscript updates must preserve that clarity

### Reviewer critiques (summary, full text in REVIEWER_LOG.md)
- No reviewer pass yet; bootstrap only

### Decision for next iteration
- Outcome: continue
- Rationale: the scaffold is ready, but the first substantive iteration must reconcile canonical evidence and manuscript-facing claims
- Specific change to plan: begin with artifact-map freeze and stale-claim audit before new experiments

### Reproduction command
Bootstrap audit was performed by direct repository inspection; no single scientific regeneration command applies yet.

## Iteration 1 entry — 2026-04-24

### Hypothesis tested
If the loop first re-freezes the canonical artifact map and regenerates benchmark-facing narrative assets directly from `results/full_bench_v9/*.json`, then the repo can eliminate the current stale-claim risk without needing a fresh benchmark rerun.

### Methods used this iteration
- Re-read `INSTRUCTIONS.md`, `CONTEXT.md`, `STATE.md`, `PLAN.md`, `RUBRIC.md`, and `REVIEWER_LOG.md`
- Audited `results/SOTA_REPORT_V9_FINAL.md` against `results/full_bench_v9/{results.json,paired_stats.json,biostat_stats.json}`
- Re-ran the benchmark reporting chain on canonical v9 artifacts:
  - `python scripts/paired_stats.py --in results/full_bench_v9`
  - `python scripts/biostat_stats.py --in results/full_bench_v9`
  - `python scripts/publication_tables.py --in results/full_bench_v9`
  - `python scripts/generate_final_report.py --in results/full_bench_v9 --out results/SOTA_REPORT_V9_FINAL.md --date 2026-04-24`
- Verified the regenerated report removed stale copied `full_bench_v6` and `N=17` references

### Key results
- Canonical benchmark evidence remains `results/full_bench_v9/{results.json,paired_stats.json,biostat_stats.json}`
- The current v9 benchmark contains 32 methods, 20 datasets, and 3 seeds (1854 evaluations)
- Regenerated statistics confirm the current rigorous Nemenyi result is `CD=11.12` with `N=20` datasets; the older copied `CD=10.90` / `N=17` sentence was stale
- `results/SOTA_REPORT_V9_FINAL.md` is now synchronized to the current v9 paired and biostat outputs
- Remaining blockers shifted from benchmark-sync drift to manuscript-package completeness: ablation support, NHANES case-study packaging, and figure/table source mapping

### Integrity checklist
- No peeking: PASS
- No silent multiple testing: PASS, benchmark report now points explicitly to canonical paired and Nemenyi outputs
- No cherry-picked baseline: PASS, no baseline set changed
- No unjustified outlier removal: PASS, no data filtered
- No asymmetric tuning: PASS, no model reruns
- No leakage: PASS, reporting-only regeneration from existing canonical artifacts
- No scope creep in claims: PASS, report language was narrowed to current evidence
- No fabricated citations or data: PASS
- No stale copy-forward numbers from older benchmark versions: PASS for `results/SOTA_REPORT_V9_FINAL.md`; still must be checked for other manuscript-facing files
- No surrogate-to-canonical label slippage: PASS, surrogate baseline caveats preserved

### Reviewer critiques (summary, full text in REVIEWER_LOG.md)
- Benchmark-version drift is fixed, but the paper package is still incomplete because ablation and NHANES case-study assets are not yet packaged as manuscript-ready evidence

### Decision for next iteration
- Outcome: continue
- Rationale: benchmark-facing drift is repaired, so the next highest-value work is narrowing or supporting the missing ablation / NHANES manuscript claims
- Specific change to plan: do not spend another iteration on v9 benchmark syncing unless a new contradiction is found; shift to manuscript-package gaps

### Reproduction command
```bash
python scripts/paired_stats.py --in results/full_bench_v9
python scripts/biostat_stats.py --in results/full_bench_v9
python scripts/publication_tables.py --in results/full_bench_v9
python scripts/generate_final_report.py --in results/full_bench_v9 \
  --out results/SOTA_REPORT_V9_FINAL.md --date 2026-04-24
```

## Iteration 1 strategy addendum — 2026-04-24

### Strategic decision
- Final paper angle should not be “DeepMix beats TabPFN overall.”
- Final paper angle should be: DeepMix-ICL preserves TabPFN-class predictive performance while offering a stronger integrated interpretation stack for environmental-mixture analysis.

### Why this angle is more defensible
- The current canonical benchmark supports top-tier / TabPFN-class performance more clearly than outright predictor superiority.
- The repository’s distinctive contribution is not a new predictor family; it is the combination of prediction, trained gates, calibrated selection, mixture-effect estimation, dose-response outputs, interaction recovery, and publication-facing reporting.
- Reviewer risk is highest when those two ideas are blurred; the manuscript should win by narrowing the predictive claim and strengthening the interpretation evidence.

### What the next iteration must prove
- Predictive claim: “not statistically distinguishable from TabPFN at the current benchmark scale” remains synchronized to `results/full_bench_v9/{results.json,paired_stats.json,biostat_stats.json}`.
- Interpretability claim: any use of “stronger” or “superior” must be tied to direct artifacts such as gates/FDR outputs, dose-response/reporting assets, psi recovery, interaction recovery, and the minimal missing ablations.
- Packaging claim: NHANES and manuscript assets must be regenerated with exact `.source` provenance.

### Decision for next iteration
- Outcome: continue
- Rationale: the benchmark story is now stable enough; the manuscript now needs a direct interpretability-evidence package rather than more benchmark-rank polishing.
- Specific change to plan: prioritize claim-to-artifact mapping, minimal ablations, and NHANES package completeness.

### Reproduction command
`Loop-control update only: strategy shift recorded in INSTRUCTIONS.md, CONTEXT.md, PLAN.md, STATE.md, RUBRIC.md, LAB_NOTEBOOK.md, and REVIEWER_LOG.md.`

## Iteration 1 gap-triage addendum — 2026-04-24

### Hypothesis tested
If the benchmark claim is now stable, then a repo-grounded gap audit should reduce the remaining work to a small explicit list: the minimum ablation rerun, the minimum NHANES/manuscript packaging work, and the exact claim-narrowing fallback if those runs are not worth doing.

### Methods used this iteration
- Re-read the loop-control files and current task brief
- Audited the current artifact surfaces for the three open paper pillars:
  - ablation support under `results/ablation/`
  - NHANES case-study packaging under `results/nhanes/` and `results/real_nhanes/`
  - manuscript package readiness under `outputs/manuscript/`
- Cross-checked the canonical evidence sources still available for the current paper angle:
  - `results/full_bench_v9/{paired_stats.json,biostat_stats.json}`
  - `results/truth_recovery/truth_recovery_psi.json`
  - `results/interaction_recovery/interaction_recovery.json`
  - `results/semi_synthetic_v2/results.json`

### Key results
- `results/ablation/` currently contains only `run.log`, and that log documents a single `hard` scenario at `seed=0` with `A0`–`A3`; there is no complete saved `A0`–`A5` artifact to support the current manuscript-outline ablation claims.
- `outputs/manuscript/` is still empty except `.gitkeep`, so the manuscript-package gate is still structurally failing even before any content review.
- `results/nhanes/` contains legacy PNG outputs plus an empty `run.log`, while `results/real_nhanes/` is empty; therefore the repo does not yet contain a reproducible manuscript-ready NHANES package with exact source provenance.
- The canonical evidence for the narrowed paper angle remains intact: v9 benchmark parity with TabPFN is supported by `paired_stats.json` and `biostat_stats.json`, while interpretability-related evidence is still split across truth recovery, interaction recovery, and semi-synthetic NHANES outputs rather than a single packaged manuscript bundle.

### Integrity checklist
- No peeking: PASS
- No silent multiple testing: PASS, this was a packaging/gap audit only
- No cherry-picked baseline: PASS, no benchmark families were changed
- No unjustified outlier removal: PASS, no data filtered
- No asymmetric tuning: PASS, no reruns performed
- No leakage: PASS, read-only audit of existing artifacts
- No scope creep in claims: PASS, the worklist narrowed claims instead of expanding them
- No fabricated citations or data: PASS
- No stale copy-forward numbers from older benchmark versions: PASS in the audited loop-control files; remaining risk now comes from incomplete packaging rather than copied benchmark numbers
- No surrogate-to-canonical label slippage: PASS, gap triage preserved the distinction between canonical JSON evidence and manuscript-facing packaging

### Reviewer critiques (summary, full text in REVIEWER_LOG.md)
- The paper still lacks a complete ablation artifact and a manuscript-ready NHANES package, so “stronger integrated interpretability” is still only partially packaged as evidence.

### Decision for next iteration
- Outcome: continue
- Rationale: the remaining work is now explicit and small enough to prioritize rather than broad strategy churn
- Specific change to plan: promote the verified minimal worklist (ablation refresh, NHANES/package build, claim-narrowing fallback) to the main resume target

### Reproduction command
```bash
find results/ablation -maxdepth 2 -type f | sort
sed -n '1,120p' results/ablation/run.log
find outputs/manuscript -maxdepth 3 -type f | sort
find results/nhanes -maxdepth 4 -type f | sort
find results/real_nhanes -maxdepth 3 -type f | sort
```

## Precision full benchmark launch addendum — 2026-04-24

### User request
Run a more precise full benchmark and update results, even if it takes multiple days.

### Methods used
- Added benchmark checkpoint/resume support before launching the expensive run.
- Corrected dataset-level Nemenyi statistics to use a complete-method case matrix rather than ranking incomplete R bridge rows through NaNs.
- Repaired final-report generation so it is not v9-hardcoded and no longer describes DeepMix-ICL/TabPFN as "statistically equivalent by design" when paired evidence shows a small TabPFN edge.
- Added `scripts/postprocess_full_benchmark.py` so completed long runs automatically regenerate all downstream artifacts.
- Smoke-tested the full chain on `outputs/results/bench_smoke_precision_20260424T022137Z`.

### Current long-running command
The full precision run is active in tmux session `deepmix_v10_precision`:

```bash
SCIPY_ARRAY_API=1 python scripts/run_full_benchmark.py \
  --suite nhanes_like,tabular,nhanes_real \
  --scenarios easy,hard,highdim,sparse,very_highdim,small_n,noisy \
  --tabular_datasets california_housing,diabetes,wine_quality_red,abalone,airfoil_self_noise,concrete,energy_efficiency \
  --nhanes_outcomes bmi,cholesterol,hba1c,arm_circumference,waist,weight \
  --seeds 0,1,2,3,4,5,6,7,8,9 \
  --epochs 200 --n-members 5 --device cuda \
  --out results/full_bench_v10_precision \
  --resume --checkpoint-every 1
```

This is `20 datasets × 10 seeds × 32 methods = 6400` evaluations. The run writes `results.json` and `run_metadata.json` after each processed evaluation.

### Automatic postprocess command
The postprocess watcher is active in tmux session `deepmix_v10_postprocess`:

```bash
python scripts/postprocess_full_benchmark.py \
  --in results/full_bench_v10_precision \
  --report-out results/SOTA_REPORT_V10_PRECISION.md \
  --date 2026-04-24 \
  --benchmark-epochs 200 \
  --display-in results/full_bench_v10_precision \
  --display-out results/SOTA_REPORT_V10_PRECISION.md \
  --wait --poll-seconds 300
```

### Verification performed before launch
```bash
pytest -q tests/test_benchmark_reporting.py tests/test_run_full_benchmark_resume.py tests/test_mixture_insights.py tests/test_publication_report.py
python -m py_compile scripts/run_full_benchmark.py scripts/biostat_stats.py scripts/generate_final_report.py tests/test_benchmark_reporting.py tests/test_run_full_benchmark_resume.py
git diff --check
SCIPY_ARRAY_API=1 python scripts/run_full_benchmark.py --suite nhanes_like --scenarios small_n --seeds 0,1,2,3,4 --methods ols,tabpfn,deepmix_icl --epochs 3 --n-members 1 --device cuda --out outputs/results/bench_smoke_precision_20260424T022137Z --resume --checkpoint-every 1
python scripts/postprocess_full_benchmark.py --in outputs/results/bench_smoke_precision_20260424T022137Z --report-out outputs/results/bench_smoke_precision_20260424T022137Z/SOTA_REPORT_SMOKE_AUTO.md --date 2026-04-24 --benchmark-epochs 3 --display-in outputs/results/bench_smoke_precision_20260424T022137Z --display-out outputs/results/bench_smoke_precision_20260424T022137Z/SOTA_REPORT_SMOKE_AUTO.md
```

### Interim status
- At launch verification, `run_metadata.json` showed the full run active with successful checkpoint writes and no failures.
- `results/full_bench_v10_precision/` is not yet promoted as canonical; it remains a running artifact until `finished_at` is non-null and postprocess completes.

### Decision
- Outcome: continue asynchronously.
- Rationale: the requested full benchmark is too long for a single interactive turn, but durable tmux execution and postprocess automation are in place.
- Next review: inspect `results/full_bench_v10_precision/{results.json,paired_stats.json,biostat_stats.json,postprocess_metadata.json}` and `results/SOTA_REPORT_V10_PRECISION.md` after completion before changing manuscript claims.

## Iteration 2 entry — 2026-04-25

### Hypothesis tested
Even though the v10 benchmark numerics reproduce, an ultra-precise code review will surface bugs that distort selection metrics, conformal coverage in the TabPFN-hybrid path, and a few presentation-level integrity issues; landing those fixes hardens the pipeline before any new compute is spent on a v11 rerun.

### Methods used this iteration
- File-by-file review of `deepmix/{api,model,training,analysis,benchmark,data}` and `scripts/{run_full_benchmark,paired_stats,biostat_stats,generate_final_report}.py`.
- Numerical replication of headline TabPFN-vs-DeepMix-ICL claim (200 paired tasks, ΔRMSE +0.0489, ICL wins 47/200) and Nemenyi CD = 10.05 against `biostat_stats.json`.
- Inspected R-bridge failure log: 222 / 6400 (3.47%) — 132 wqs_r, 70 bkmr_r, 20 qgcomp_r — all R-side convergence errors; correctly excluded by complete-case Nemenyi but still appear in paired Wilcoxon with reduced n.

### Key results
- Defect inventory (worst-impact first):
  - **B1 — `selection_metrics` ignored `pred_selected` when `importance` was also given.** The function silently re-thresholded `|importance|/max(|importance|) >= 0.5`, so callers that supplied both inputs (every NHANES-like F1 reporter in the benchmark) were not measuring their own explicit selection rule. Fixed in `deepmix/benchmark/metrics.py` so `pred_selected` takes precedence; `importance` is now used only for AUROC.
  - **B2 — TabPFN-hybrid conformal sigma asymmetry.** When the calibration split could not produce a usable DeepMix-ensemble std, predict-time still tried to blend a fresh DM-std into sigma, breaking the split-conformal coverage guarantee. Fixed in `deepmix/api.py` with a single `_build_local_sigma` helper and an explicit `cal_time` switch; predict-time now defers to the cached cal-side decision.
  - **B3 — MLP / FT-Transformer baselines selected the lowest TRAINING loss.** Fixed in `deepmix/benchmark/baselines.py` — both baselines now hold out 15% of rows for an internal validation split, do early-stop on val loss with patience 25.
  - **B7 — `dose_response_tabpfn` reported `response_std` as if it were predictor uncertainty.** Renamed to `response_spread_across_rows` with the docstring made explicit; the legacy key is kept as an alias to keep older saved dumps loadable.
  - **B8 — `nhanes_like` simulator standardized X before the train/test split.** Fixed in `deepmix/benchmark/nhanes_like.py`: response generator still uses an all-data scaled X (so coefficient magnitudes stay comparable across seeds), but the modeling X handed to downstream models now uses train-only μ/σ.
  - **C1 — permutation p-values shared a single rep-level permutation across features.** Fixed in `deepmix/analysis/pvalues.py` and `deepmix/api.py::_permutation_pvalues_tabpfn` — every (rep, j) iteration now draws its own permutation, restoring the BH independence/PRDS justification.
  - **C3 / C4 — report Section 1 mean rank lacked provenance vs. Section 8 / `bootstrap_rank_ci`; WQS Δ RMSE magnitude was not annotated.** Fixed in `scripts/generate_final_report.py` with explicit aggregation captions and an inline footnote on the Python `wqs` surrogate's bootstrap-driven RMSE inflation.
- Notes left unfixed (intentional, documented in the review): the NHANES placeholder LOD constants in `deepmix/data/nhanes.py:_METAL_LOD` already carry an explicit publication-grade warning; replacing them requires CDC cycle-specific Analytic Notes that are out of code scope. Manuscript-facing pipeline must run with audited LODs before publication.
- Added `tests/test_review_fixes_2026_04_25.py` with five regression tests pinning B1/B2/B7/B8/C1.

### Integrity checklist
- No peeking: PASS
- No silent multiple testing: N/A (no new experiment).
- No cherry-picked baseline: PASS — every fix is unidirectional repair, no benchmark cells re-run.
- No unjustified outlier removal: N/A.
- No asymmetric tuning: PASS — MLP and FT-Transformer now use the same hold-out-then-early-stop recipe DeepMix uses.
- No leakage: PASS — `nhanes_like` train-only standardization closes the only leakage surface I found.
- No scope creep in claims: PASS — manuscript wording was not changed; only the report generator footnotes added provenance.
- No fabricated citations or data: PASS.
- No stale copy-forward numbers: PASS (provenance footnote forces future generations to disclose aggregation level).
- No surrogate-to-canonical label slippage: PASS — added an explicit "Python surrogate inflation" caveat under Section 5.

### Reviewer critiques
- B1 / B2 are the load-bearing fixes; everything else is documentation-grade. The next compute opportunity should refresh the v10 benchmark cells that depended on B1's F1 numbers and B3's MLP/FT-Transformer RMSE; until then the existing v10 numbers stay usable but should be flagged as "pre-fix" in the Methods section.

### Decision for next iteration
- Outcome: continue.
- Rationale: defects fixed, regression tests landed, headline statistical claims unchanged.
- Specific change to plan: when the next benchmark refresh runs, re-record F1 (B1) and MLP / FT-Transformer RMSE (B3); regenerate `results/full_bench_v11_*` and a refreshed `SOTA_REPORT_V11_*.md` with the new provenance captions.

### Reproduction command
```bash
pytest -q tests/test_review_fixes_2026_04_25.py tests/test_benchmark.py tests/test_analysis.py tests/test_robustness_guards.py tests/test_selection_utils.py tests/test_api.py tests/test_envtox_baselines.py tests/test_new_baselines.py tests/test_new_analysis.py
```

## Iteration 2 interpretability benchmark entry — 2026-04-26

### Hypothesis tested
The paper can support a stronger interpretability narrative if the repo adds a reproducible benchmark layer that measures explanation recovery directly rather than relying on API feature lists.

### Methods used this iteration
- Added `scripts/interpretability_benchmark.py` with reusable metrics for active recovery, importance fidelity, direction fidelity, interaction recovery, dose-response fidelity, and uncertainty/FDR calibration.
- Added `tests/test_interpretability_benchmark.py` to lock the metric layer without fitting TabPFN or DeepMix.
- Generated `results/interpretability_benchmark/` from existing artifacts:
  - `results/full_bench_v10_precision/results.json`
  - `results/truth_recovery/truth_recovery_psi.json`
  - `results/interaction_recovery/interaction_recovery.json`
  - deterministic `--synthetic-demo` metric smoke rows
- Regenerated `results/SOTA_REPORT_V9_FINAL.md` because the reporting regression test showed drift between the current report generator and the committed V9 report.

### Key results
- `results/interpretability_benchmark/interpretability_summary.json` reports DeepMix-ICL active-recovery F1 0.850 ± 0.152 and AUROC-selection 0.971 ± 0.053 over 70 NHANES-like tasks.
- DeepMix-ICL interaction recovery has AUROC 0.970 ± 0.028 and AUPRC 0.585 ± 0.272 across 4 interaction-recovery rows.
- DeepMix-ICL psi recovery has mean absolute bias 0.0567, but 95% CI coverage is only 0.333 across 12 rows; this is a limitation and should not be marketed as calibrated uncertainty.
- The new report includes `INTERPRETABILITY_BENCHMARK.source`, so the artifact is reproducible from one command.

### Integrity checklist
- No peeking: PASS — all benchmark summaries were derived from pre-existing result JSON plus deterministic synthetic smoke rows.
- No silent multiple testing: PASS — FDR metrics are explicit and no new significance claim was introduced.
- No cherry-picked baseline: PASS — all selection rows with finite metrics from `full_bench_v10_precision/results.json` are included.
- No unjustified outlier removal: PASS.
- No asymmetric tuning: PASS — no model fitting or tuning was performed in this iteration.
- No leakage: PASS — this iteration summarizes existing artifacts and adds pure metric tests.
- No scope creep in claims: PASS — report explicitly states this is not predictor superiority evidence.
- No fabricated citations or data: PASS.
- No stale copy-forward numbers from older benchmark versions: PASS — V9 report was regenerated after drift was detected.
- No surrogate-to-canonical label slippage: PASS — the report preserves source paths and surrogate caveats are left intact.

### Verification
```bash
python -m py_compile scripts/interpretability_benchmark.py tests/test_interpretability_benchmark.py
pytest -q tests/test_interpretability_benchmark.py tests/test_mixture_insights.py tests/test_benchmark_reporting.py
pytest -q tests/test_review_fixes_2026_04_25.py tests/test_benchmark.py tests/test_analysis.py tests/test_robustness_guards.py tests/test_selection_utils.py tests/test_api.py
git diff --check
```

### Decision for next iteration
- Outcome: continue.
- Rationale: the interpretability evidence package is now real and reproducible, but manuscript readiness still requires either a v11 post-fix refresh and/or an ablation/NHANES packaging pass.
- Specific change to plan: use `results/interpretability_benchmark/` as the claim-to-artifact anchor for interpretability, and explicitly disclose psi CI coverage as a current limitation.

## Iteration 2 structural implementation entry — 2026-04-27

### Hypothesis implemented
DeepMix should not replace the TabPFN-class prediction backbone first. It should expose a first-class environmental-mixture explanation API that turns gates, FDR evidence, pairwise synergy screens, dose-response directions, psi sensitivity estimators, calibration diagnostics, provenance, and plain-language limitations into one reproducible object.

### Changes landed
- Added `DeepMixSOTA.explain_mixture()` as the high-level public interpretability API.
- Added `mixture_effect_psi(estimator="sensitivity_union")` for conservative manuscript reporting across TabPFN and qgcomp ψ intervals.
- Added `deepmix/analysis/mixture_explanation.py` for JSON conversion, deployed-predictor dose-response curves, direction summaries, and markdown explanation reports.
- Added `scripts/run_interpretability_sota.py` as an opinionated wrapper that regenerates the manuscript-facing interpretability evidence package.
- Added `tests/test_mixture_explanation_api.py` plus wrapper CLI coverage in `tests/test_interpretability_benchmark.py`.
- Regenerated `results/interpretability_sota/` from the current v10/truth/interaction artifacts.

### Verification
```bash
python -m py_compile deepmix/analysis/mixture_explanation.py deepmix/api.py scripts/interpretability_benchmark.py scripts/run_interpretability_sota.py tests/test_mixture_explanation_api.py tests/test_interpretability_benchmark.py
pytest -q tests/test_api.py tests/test_mixture_explanation_api.py tests/test_interpretability_benchmark.py tests/test_mixture_insights.py tests/test_benchmark_reporting.py
pytest -q tests/test_tabpfn_hybrid.py tests/test_review_fixes_2026_04_25.py tests/test_benchmark.py tests/test_analysis.py tests/test_robustness_guards.py tests/test_selection_utils.py
python scripts/run_interpretability_sota.py --full-bench results/full_bench_v10_precision --truth-recovery results/truth_recovery --interaction-recovery results/interaction_recovery --seeds 0,1,2 --scenarios easy,hard --out results/interpretability_sota
git diff --check
```

### Decision for next iteration
- Outcome: continue.
- Rationale: the explanation API and SOTA wrapper are implemented and tested, but psi interval calibration is still weak in the benchmark evidence.
- Next target: repair or narrow `mixture_effect_psi` uncertainty calibration, then run v11 and regenerate both predictive and interpretability artifacts.
