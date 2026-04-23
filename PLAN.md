# Current Plan

## Change log
- Iter 1: initial plan seeded from the user's request and a bootstrap audit of the current repo, scripts, results, and manuscript-facing files

## Research question
Can this repository be upgraded from a partially synchronized analysis pipeline into a publication-ready DeepMix-ICL methods package whose claims are tightly anchored to canonical benchmark, recovery-study, and case-study artifacts?

## Hypothesis for this iteration
If the loop first reconciles narrative claims with the current canonical v9 benchmark and auxiliary JSON artifacts, then completes the missing paper-critical gaps (especially stale report text, ablation completeness, NHANES case-study packaging, and manuscript asset reproducibility), the repo can support a defensible manuscript without overclaiming predictor novelty.

## Claim boundary for this iteration
This iteration may claim only that the repo has an existing multi-axis analysis pipeline with identifiable canonical outputs and identifiable manuscript gaps. It may not claim new performance improvements, completed ablations, or finished case-study evidence until those outputs are regenerated or explicitly verified.

## Experiments / analyses / fixes to run this iteration
1. Audit the current pipeline end-to-end against canonical artifacts and list all stale or contradictory manuscript-facing claims.
2. Freeze the canonical artifact policy for benchmark, psi recovery, interaction recovery, and semi-synthetic NHANES evidence.
3. Repair scripts or report-generation paths that still point to old benchmark versions or copied statistics.
4. Regenerate or verify manuscript-facing benchmark summaries and publication tables from the chosen canonical JSON files.
5. Determine whether the missing ablation and NHANES case-study pieces require new runs, narrower claims, or both.
6. Draft or refresh the manuscript package under `outputs/manuscript/` using only verified artifacts.
7. Run an adversarial review focused on overclaiming, stale numbers, surrogate labeling, and statistical defensibility.

## Canonical artifact if this iteration succeeds
The current canonical evidence map remains:

- `results/full_bench_v9/{results.json,paired_stats.json,biostat_stats.json}`
- `results/truth_recovery/truth_recovery_psi.json`
- `results/interaction_recovery/interaction_recovery.json`
- `results/semi_synthetic_v2/results.json`

If regenerated, the replacement canonical artifacts must be explicitly named and reflected in `CONTEXT.md` addenda and `LAB_NOTEBOOK.md`.

## Outcome criteria
- Success: canonical artifact map is explicit, stale report paths/numbers are fixed or fenced off, manuscript-facing assets are synchronized to current evidence, and the next manuscript iteration can proceed without claim-boundary ambiguity
- Mixed evidence: some manuscript/report inconsistencies are resolved, but missing ablation or case-study support still blocks a full paper-ready package
- Failure: canonical artifacts remain ambiguous, report numbers still contradict JSON evidence, or the pipeline cannot reproduce the current headline claims
