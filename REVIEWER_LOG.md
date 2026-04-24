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
