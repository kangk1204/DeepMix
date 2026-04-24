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
