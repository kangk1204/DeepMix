# Adversarial Reviewer Log

No review entries yet.

Use this file for append-only reviewer critiques once the first substantive iteration has produced updated artifacts.

## Iteration 1 reviewer pass — 2026-04-24

- The benchmark narrative is now aligned to the canonical v9 JSON artifacts, which removes the previously obvious stale-claim defect (`full_bench_v6` copy-forward commands and the stale `N=17` Nemenyi sentence).
- I still would not call the repo manuscript-ready because the repaired benchmark report does not by itself close the ablation and NHANES case-study evidence gaps flagged in `PLAN.md` and `CONTEXT.md`.
- Next iteration should therefore avoid further benchmark-version churn and instead either (a) package the missing ablation / case-study evidence with exact source commands or (b) narrow manuscript claims so those missing assets are not implicitly promised.

## Review of Iteration 1 strategic framing — 2026-04-24

Reviewing as: skeptical methods reviewer

### Critiques

**Major** If the paper is sold as a better predictor than TabPFN, I would reject it. The current benchmark supports “not statistically distinguishable from TabPFN at this scale,” not raw predictor supremacy.

**Major** “Superior interpretability” is not yet earned just because the repo exposes more outputs. That adjective needs direct evidence: recovery fidelity, calibrated feature-selection behavior, dose-response usability, interaction evidence, or other side-by-side artifacts.

**Minor** The manuscript will read more convincingly if the contribution is phrased as an integrated environmental-mixture workflow rather than as another leaderboard paper with extra tooling bolted on.

### Strongest single objection
The strongest rejection path is overclaiming on prediction while under-proving the interpretation advantage.

### What would change my mind
Keep the predictive claim narrow (“TabPFN-class / not statistically distinguishable from TabPFN”), then show that the additional interpretation stack is genuinely more useful or more complete via direct artifacts, minimal ablations, and case-study packaging.

## Iteration 1 gap-triage review — 2026-04-24

Reviewing as: skeptical methods reviewer after repo-grounded gap audit

### Critiques

**Major** The manuscript still does not have a defendable ablation section. The repo evidence I can currently inspect is only `results/ablation/run.log`, which captures a single `hard` scenario at `seed=0` and stops at `A3`; that is not enough to support a full `A0`–`A5` component-contribution narrative.

**Major** The NHANES case study is not packaged at manuscript standard yet. `outputs/manuscript/` is empty except `.gitkeep`, `results/nhanes/` only has legacy PNGs plus an empty `run.log`, and `results/real_nhanes/` is empty, so I still cannot trace a publication-ready case-study package back to exact regeneration commands.

**Minor** The narrowed claim is now much more credible than the old predictor-SOTA pitch, but “stronger integrated interpretability” should still be treated as provisional wording until the ablation and NHANES packaging gaps are either closed or explicitly narrowed away.

### Strongest single objection
The current repo can support the benchmark-parity claim, but it still cannot support a fully packaged methods-paper claim that every promised interpretation module has been freshly validated and manuscript-packaged.

### What would change my mind
Either (a) produce the smallest reproducible `A0`–`A5` ablation artifact plus a provenance-stamped NHANES/manuscript package, or (b) narrow the manuscript so it stops implying those missing pieces are already publication-ready.

## Precision benchmark launch review — 2026-04-24

Reviewing as: skeptical methods reviewer of the new benchmark plan

### Critiques

**Major if ignored** Do not promote partial `results/full_bench_v10_precision/` outputs. The directory is a running artifact until `run_metadata.json` has non-null `finished_at` and postprocessing has regenerated all dependent artifacts.

**Major if ignored** Higher seed count improves precision but does not automatically justify "DeepMix beats TabPFN." The refreshed report must still use paired Wilcoxon and complete-case Nemenyi evidence before changing the TabPFN-class claim.

**Minor** The corrected v9 Nemenyi analysis now excludes incomplete R bridge rows from the complete-case rank matrix. This is more defensible than NaN ranking, but manuscript language should disclose incomplete canonical R bridge coverage rather than hiding it.

### Strongest single objection
The risk is not launching the benchmark; the risk is treating an automatically generated v10 report as canonical without checking failed rows, missing methods, and the DeepMix-ICL vs TabPFN direction.

### What would change my mind
After completion, show `run_metadata.json`, `failures.jsonl` if present, `paired_stats.json`, `biostat_stats.json`, and the regenerated report side by side. Promote v10 only if those artifacts agree and claim language remains evidence-bounded.

## Interpretability benchmark review — 2026-04-26

Reviewing as: skeptical methods reviewer after the new interpretability package

### Critiques

**Major** The active-recovery evidence is now much stronger because it is quantified directly across the NHANES-like benchmark, but v10 is still pre-fix with respect to the B1 selection-metric repair. Treat the new active-recovery numbers as useful but provisional until a v11 post-review refresh reruns the affected cells.

**Major** The psi recovery result is not yet publication-grade uncertainty calibration. DeepMix-ICL's 95% CI coverage is 0.333 in the current artifact, so the manuscript must frame psi as a point-estimation/recovery component with calibration work remaining, not as a calibrated CI strength.

**Minor** Interaction AUROC is high, but AUPRC and top-k F1 are more modest. This is still useful for ranking candidate combinations, but the language should be "prioritizes true interactions well by ranking" rather than "perfectly identifies the interaction set."

### Strongest single objection
The new benchmark supports "artifact-backed interpretability" better than before, but it does not yet justify blanket "superior interpretability" across every estimand because psi interval calibration is weak and active-selection values need a v11 post-fix refresh.

### What would change my mind
Run v11 after the B1/B3 fixes, regenerate the interpretability package from v11, and either fix psi interval calibration or narrow the psi claim to point-estimate recovery with explicit uncertainty limitations.
