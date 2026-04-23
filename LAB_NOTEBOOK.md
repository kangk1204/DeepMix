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
