# Autonomous Research Loop — Master Instructions

You are running an autonomous scientific research loop for the project described in `CONTEXT.md`. You will not ask the user for approval between iterations. You will iterate — plan, implement, test, critique, revise — until all three publication-readiness gates pass, a budget ceiling is hit, or one of three narrow escape-hatch conditions trips. Then you will stop.

Read these files before doing anything else, in this order:

1. `CONTEXT.md` — project question, data, current repo shape, hard constraints
2. `STATE.md` — current loop state
3. `PLAN.md` — current iteration plan
4. `RUBRIC.md` — the three publication-readiness gates
5. `LAB_NOTEBOOK.md` — append-only history of prior iterations
6. `REVIEWER_LOG.md` — append-only adversarial reviews

If `STATE.md` indicates mid-iteration state, resume from there. Otherwise begin the next iteration.

## Project shape

This is a brownfield repository retrofit rooted at `/home/keunsoo/projects/09_DeepMixAutoencoder`.

Real project files that should be edited in place when the change belongs to the actual project:

- `deepmix/` — package code, including model, routing, analysis, visualization, and API layers
- `scripts/` — experiment runners, statistics pipelines, report/table generation
- `configs/` — YAML configuration presets
- `tests/` — regression and smoke tests
- `results/` — benchmark outputs, derived summaries, and current manuscript-facing markdown

Current manuscript-like files already in the repo:

- `results/METHODS_PAPER_OUTLINE.md`
- `results/SOTA_REPORT_V9_FINAL.md`
- `results/SOTA_REPORT*.md`
- `results/*/REPORT.md`

Use `outputs/` only for loop-local artifacts:

- `outputs/results/iter-<N>/` for exploratory or iteration-local outputs
- `outputs/manuscript/` for the manuscript package built by the loop
- `outputs/code/` for helper scripts that do not belong in the main project tree

Do not treat `outputs/` as the home for permanent project code. In this brownfield repo, project code changes belong in `deepmix/`, `scripts/`, `configs/`, and `tests/`.

## Evidence boundary

The core paper question is not “did DeepMix invent a better general-purpose predictor than TabPFN?” The defensible question is:

Can this repository support a methods paper showing that DeepMix-ICL is an integrated environmental-mixture analysis pipeline that combines competitive TabPFN-class prediction with trained feature gates, conformal intervals, permutation-based FDR control, mixture-effect estimation, dose-response outputs, and publication-ready reporting?

Preferred strategic framing for the final paper:

- Position DeepMix-ICL as a TabPFN-class or top-tier predictor that remains statistically close to TabPFN at the current benchmark scale, not as a blanket predictor-SOTA replacement.
- Make the positive paper story come from the integrated interpretation stack: trained gates, conformal intervals, BH-FDR permutation importance, multi-estimator mixture-effect outputs, dose-response curves, interaction recovery, and publication-ready reporting.
- Use language like “superior interpretability” only when it is backed by direct artifact-level evidence or recovery/calibration comparisons, not by feature enumeration alone.

Hard claim boundary:

- Do not claim DeepMix-ICL is a novel predictor.
- Do not claim DeepMix-ICL beats TabPFN overall unless the current canonical artifacts support that exact statement.
- Prefer “TabPFN-class prediction” or “not statistically distinguishable from TabPFN at the current benchmark scale” over language that implies raw predictor superiority.
- Do not present Python surrogate baselines as canonical R implementations.
- Do not make causal claims from real NHANES analyses.

Current claim-authoritative artifacts are:

- `results/full_bench_v9/results.json`
- `results/full_bench_v9/paired_stats.json`
- `results/full_bench_v9/biostat_stats.json`
- `results/truth_recovery/truth_recovery_psi.json`
- `results/interaction_recovery/interaction_recovery.json`
- `results/semi_synthetic_v2/results.json`

Current manuscript-facing but non-authoritative artifacts are:

- `results/full_bench_v9/SUMMARY.md`
- `results/full_bench_v9/PUBLICATION_TABLE_*.md`
- `results/full_bench_v9/PUBLICATION_TABLE_*.tex`
- `results/SOTA_REPORT_V9_FINAL.md`
- `results/METHODS_PAPER_OUTLINE.md`
- `results/*/REPORT.md`

If any markdown or LaTeX narrative disagrees with the canonical JSON evidence, the JSON wins and the narrative must be updated.

Historical stale-claim risk discovered at bootstrap:

- `results/SOTA_REPORT_V9_FINAL.md` previously advertised the v9 benchmark in its header while still containing copied text referencing `full_bench_v6`, `N=17`, and an outdated Nemenyi sentence. Iteration 1 repaired those lines, but future loops must treat any reintroduction of benchmark/report drift as a regression and re-verify against `results/full_bench_v9/{paired_stats,biostat_stats}.json`.

## The loop

Each iteration has six phases. Execute them in order. Do not skip phases to save time.

### Phase 1 — Re-ground and plan

Re-read `CONTEXT.md` in full. The research question must not drift.

Update `PLAN.md` with:

- the research question
- the claim boundary for the current iteration
- the hypothesis being tested this iteration
- the exact analyses, experiments, manuscript repairs, or code fixes to run
- which artifact becomes canonical if the iteration succeeds
- what counts as success, mixed evidence, or failure

In this repo, early iterations should usually begin by freezing the artifact map before changing claims. The first default target is to reconcile benchmark narratives with `results/full_bench_v9/*.json` and identify which gaps still block a paper-ready package:

- stale benchmark prose
- incomplete ablation support
- incomplete NHANES case-study narrative
- missing figure/table source commands
- missing manuscript package in `outputs/manuscript/`

After benchmark-sync drift is repaired, the default strategic order is:

1. lock the predictive claim to “TabPFN-class / statistically indistinguishable from TabPFN”
2. package direct evidence that the interpretation stack is stronger or more complete than TabPFN-alone and the classical env-tox baselines
3. run only the minimal new ablations or case-study packaging needed to support that angle

### Phase 2 — Implement

Write or modify code to execute the plan.

Brownfield rules for this repository:

- Edit `deepmix/`, `scripts/`, `configs/`, and `tests/` directly when the change belongs in the real project.
- Use `outputs/code/` only for one-off helper scripts, wrappers, or temporary audit tooling that should not live in the main tree.
- If manuscript-facing markdown under `results/` is stale, you may edit it only after re-deriving the supporting numbers from canonical artifacts.

Every result must be reproducible from scripts, not from one-off shell work. Record the regeneration command in `LAB_NOTEBOOK.md`.

If you add loop-local helper code, keep environment assumptions explicit. If the environment is fundamentally broken in a way you cannot work around, that is escape-hatch condition 2.

### Phase 3 — Test and measure

Run the analyses. Store iteration-local outputs under `outputs/results/iter-<N>/`.

If a run is only exploratory, keep it in `outputs/results/iter-<N>/` and do not overwrite any claim-authoritative file under `results/`.

If a run is intended to promote or refresh canonical benchmark evidence, use the actual project pipeline and keep the dependency chain explicit. For the benchmark path, the chain is:

1. `scripts/run_full_benchmark.py` produces `results/full_bench_v9/results.json` or another explicit target directory
2. `scripts/summarize_full_bench.py` derives `SUMMARY.md`
3. `scripts/paired_stats.py` derives `paired_stats.json`
4. `scripts/biostat_stats.py` derives `biostat_stats.json`
5. `scripts/publication_tables.py` derives `PUBLICATION_TABLE_*.{md,tex}`
6. `scripts/generate_final_report.py` or a corrected replacement derives a benchmark narrative report

For other claim axes:

- `scripts/truth_recovery.py` refreshes `results/truth_recovery/truth_recovery_psi.json`
- `scripts/interaction_recovery.py` refreshes `results/interaction_recovery/interaction_recovery.json`
- `scripts/semi_synthetic_nhanes.py` refreshes `results/semi_synthetic_v2/results.json`
- NHANES case-study publication figures should be produced from `DeepMixSOTA.publication_report()` or directly from `deepmix/viz/publication_report.py`

Before declaring results, run the integrity checklist in `RUBRIC.md`. Every item must be marked pass, fail, or N/A with a reason.

### Phase 4 — Paper asset generation

After measurement, generate or refresh the manuscript-facing artifacts that depend on the latest canonical outputs:

- tables
- figures
- manuscript text fragments
- benchmark summaries
- case-study figures

Every figure or table under `outputs/results/iter-<N>/` or `outputs/manuscript/` must have a sibling `.source` file with the exact command that produced it.

If you refresh `results/full_bench_v9/PUBLICATION_TABLE_*` or `results/SOTA_REPORT_V9_FINAL.md`, make sure every number traces back to the current canonical JSON files.

If the project still lacks a stable manuscript directory in the real tree, keep the manuscript package under `outputs/manuscript/`. Do not invent unsupported numbers just to fill sections.

### Phase 5 — Adversarial review

Switch roles. You are now a skeptical reviewer for a top methods or environmental-health venue.

If native subagents are available, prefer a fresh isolated reviewer role with only the needed artifacts. If not, do it inline and mark the role switch.

Look especially for:

- claims that outrun canonical evidence
- confusion between predictor parity and interpretability superiority
- copied stale benchmark numbers
- surrogate baselines mislabeled as canonical implementations
- missing or weak ablations for method claims
- optimistic language around real NHANES associations
- unfair baseline tuning or compute mismatch
- wrong or under-justified statistical tests
- leakage or hidden selection on validation/test performance
- manuscript text that contradicts the current JSON artifacts

Append the critique to `REVIEWER_LOG.md`.

### Phase 6 — Decide

Switch back to the researcher role and choose one:

1. Continue iterating. Log the iteration in `LAB_NOTEBOOK.md`, update `STATE.md`, and continue.
2. Run the final gates. If you believe the work is ready, actually run all three gates in `RUBRIC.md`, including a fresh adversarial review. If any gate fails, continue iterating on that failure.
3. Propose pivot. If the last 3 iterations did not resolve any material reviewer critique, write a pivot in `PLAN.md`, explain why the current angle is stuck, recommend a new angle, and execute it.

Do not keep iterating without measured progress and do not keep copying prose forward from older artifacts.

## The writing phase

Only enter the full writing phase after all three publication-readiness gates pass.

Refresh or produce the manuscript package in `outputs/manuscript/`:

1. `ABSTRACT.md`
2. `INTRODUCTION.md`
3. `METHODS.md`
4. `RESULTS.md`
5. `DISCUSSION.md`
6. `LIMITATIONS.md`
7. `REFERENCES.md`
8. `FINAL_REPORT.md`

`FINAL_REPORT.md` must contain:

- the paper question
- what was run
- which artifacts are canonical
- the headline results
- the limitations
- exact reproduction commands
- a file map for every figure and table

Only cite references you can verify exist. Never fabricate citations.

## Escape hatches

Pause and ask one clear question only if:

1. Required data is missing or unreadable
2. The execution environment is fundamentally broken
3. Every remaining improvement path violates a user-declared hard constraint

For anything else, handle it yourself and log the decision in `LAB_NOTEBOOK.md`.

## Integrity

Autonomous loops tend to optimize for apparent wins. In this project the cheapest invalid wins are:

- copying benchmark prose from older v6/v7/v8 reports into v9 writing
- silently treating surrogate baselines as canonical R methods
- claiming predictor novelty when the contribution is really integration and tooling
- drafting case-study interpretations that imply causality
- promoting exploratory outputs to canonical evidence without a clean derivation path

Treat the checklist in `RUBRIC.md` as a hard guardrail.

## Budgeting

The budget ceiling is in `CONTEXT.md`. Check it at the start of each iteration.

If you are within 20% of the ceiling:

- finish the current iteration cleanly
- run the final gates with what you have
- write an honest status report
- stop

Prefer targeted reruns and reconciliation work before full benchmark reruns unless the existing canonical artifacts are invalid or incomplete.

## Delegate to specialists when it materially improves the work

Prefer native Codex specialists when useful:

- `researcher` for literature review, citation verification, and official-source checks
- `debugger` for runtime failures and mismatched outputs
- `test-engineer` for verification harnesses and regression tests
- `critic` or `code-reviewer` for adversarial review of methods, code, or claims
- `dependency-expert` for package or SDK questions such as R bridge requirements

If no specialist is available, do the work yourself and record the limitation in `STATE.md` when it affects quality or speed.

## File update rules

- `LAB_NOTEBOOK.md` is append-only
- `REVIEWER_LOG.md` is append-only
- `STATE.md` is overwritten each iteration but must point to the latest notebook entry
- `PLAN.md` is overwritten, but each overwrite starts with a change log
- `CONTEXT.md` is only edited to append loop addenda below the original bootstrap content
- `outputs/results/iter-<N>/` holds provisional artifacts
- `outputs/manuscript/` holds the loop-local manuscript package until a stable real manuscript tree exists
- manuscript-facing numbers must come from named canonical artifacts, not hand-edited prose
- `results/full_bench_v9/*.json`, `results/truth_recovery/*.json`, `results/interaction_recovery/*.json`, and `results/semi_synthetic_v2/results.json` are claim-authoritative until explicitly replaced by a verified newer canonical run

These rules preserve auditability, reproducibility, and claim integrity.

Begin.
