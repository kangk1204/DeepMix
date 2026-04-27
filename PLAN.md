# Current Plan

## Change log
- Iter 1: initial plan seeded from the user's request and a bootstrap audit of the current repo, scripts, results, and manuscript-facing files
- Iter 1 update: canonical benchmark artifact map re-confirmed against `results/full_bench_v9/*.json`; stale copied report text repaired by regenerating `results/SOTA_REPORT_V9_FINAL.md` from current paired/biostat outputs; next loop should focus on remaining manuscript-package gaps rather than benchmark version drift
- Iter 1 strategy update: final paper angle narrowed to “TabPFN-class predictive performance plus stronger integrated interpretability”; future work should support that claim directly instead of chasing raw predictor-SOTA wording
- Iter 1 gap-triage update: verified that the remaining blockers are narrower than “redo the paper” — the ablation evidence is still only a stale partial `A0`–`A3` single-scenario log under `results/ablation/run.log`, `outputs/manuscript/` is still empty except `.gitkeep`, and the current NHANES artifact area is not yet a manuscript-ready reproducible package
- Iter 2 interpretability update: added `scripts/interpretability_benchmark.py`, `tests/test_interpretability_benchmark.py`, and `results/interpretability_benchmark/` as a direct artifact-backed interpretability evidence layer. This supports active-recovery and interaction-ranking claims, but it also exposes weak psi CI coverage that must be treated as a limitation.
- Iter 2 structural implementation update: added `DeepMixSOTA.explain_mixture()`, `deepmix/analysis/mixture_explanation.py`, `scripts/run_interpretability_sota.py`, and `tests/test_mixture_explanation_api.py`. The next improvement should target psi interval calibration or v11 post-fix benchmark refresh, not another API surface expansion.

## Research question
Can this repository be upgraded from a partially synchronized analysis pipeline into a publication-ready DeepMix-ICL methods package whose claims are tightly anchored to canonical benchmark, recovery-study, and case-study artifacts, while landing on the more defensible angle of TabPFN-class prediction plus stronger integrated interpretability?

## Hypothesis for this iteration
If the loop explicitly reframes the paper around predictive parity with TabPFN and then packages direct evidence for the interpretation stack advantage, the manuscript can become both stronger and easier to defend than a generic “SOTA predictor” pitch.

## Claim boundary for this iteration
This iteration may claim:

- DeepMix-ICL is a top-tier or TabPFN-class predictor at the current benchmark scale
- DeepMix-ICL is not statistically distinguishable from TabPFN on the current canonical benchmark unless stronger evidence emerges
- the paper's upside should come from the integrated interpretation stack, but only where that advantage is tied to direct supporting artifacts

This iteration may not claim:

- that DeepMix-ICL beats TabPFN overall as a predictor
- that interpretability is “superior” without direct comparative or recovery-based evidence
- that missing ablation or NHANES packaging work is complete before those assets are regenerated and reviewed

## Experiments / analyses / fixes to run this iteration
1. Build a claim-to-artifact matrix for the three target paper pillars:
   - TabPFN-class predictive performance
   - stronger integrated interpretability / mixture-analysis outputs
   - publication-ready end-to-end workflow
2. Freeze benchmark wording to the supported predictive-parity language:
   - “TabPFN-class” / “not statistically distinguishable from TabPFN”
   - no raw predictor-superiority language
3. Package the direct evidence required to justify a stronger interpretability claim:
   - trained-gate outputs
   - BH-FDR permutation-selection artifacts
   - dose-response and publication-report outputs
   - psi recovery and interaction recovery summaries
   - status: `results/interpretability_benchmark/` now packages these summaries with source-command provenance; use it for claim-to-artifact mapping.
4. Identify the minimal missing ablations needed to show predictive retention while the interpretation stack is added. This is now the top unresolved technical gap.
5. Decide whether NHANES case-study packaging needs a targeted rerun or a narrower manuscript claim, then capture exact figure/table source commands.
6. Draft `outputs/manuscript/` around the final strategic angle rather than around benchmark-rank marketing.
7. Run an adversarial review focused on the two failure modes most likely to get rejected:
   - overclaiming predictor superiority over TabPFN
   - calling interpretability “superior” without direct evidence

## Verified minimal remaining worklist

### must-run ablations
1. Refresh ablation evidence beyond the stale partial `A0`–`A3` single-scenario output in `results/ablation/run.log`; there is currently no complete reproducible `A0`–`A5` artifact in the repo that can support the manuscript's ablation section.
2. Minimal acceptable rerun: one explicit `A0`–`A5` sweep with predictive-retention metrics (`RMSE`, coverage, interval width, `n_selected`, ψ CI width) plus exact regeneration command provenance.
3. If compute is tight, the highest-value ablation question is whether `A4` (BH-FDR) and `A5` (full DeepMix-ICL) add manuscript-relevant interpretability outputs beyond `A3` without materially degrading TabPFN-class prediction.

### NHANES/package tasks
1. Build the first real manuscript package under `outputs/manuscript/`; the directory is currently empty except `.gitkeep`, so Gate 3 cannot pass yet.
2. Re-run or re-package the NHANES case-study artifacts with exact source commands; the current repo only exposes legacy `results/nhanes/*.png` files plus an empty `results/nhanes/run.log`, which is insufficient for a publication-ready case-study bundle.
3. Freeze a claim-to-artifact map that ties every manuscript-facing benchmark / recovery / NHANES statement to current canonical JSON or to a newly regenerated reproducible package.

### claim-narrowing fallback
1. If the ablation rerun is not worth the cost this iteration, explicitly downgrade the paper package to say that module-by-module ablation completeness is still pending rather than implying that every component contribution has been re-validated.
2. If NHANES packaging is not regenerated, keep the real-data section as a provisional demonstration and avoid any wording that implies publication-ready epidemiologic packaging.
3. Keep the predictive claim at “TabPFN-class / not statistically distinguishable from TabPFN,” and reserve any “stronger” interpretability wording for cases with direct artifact evidence rather than API surface area alone.

## Canonical artifact if this iteration succeeds
The current canonical evidence map remains:

- `results/full_bench_v9/{results.json,paired_stats.json,biostat_stats.json}`
- `results/truth_recovery/truth_recovery_psi.json`
- `results/interaction_recovery/interaction_recovery.json`
- `results/semi_synthetic_v2/results.json`

If regenerated, the replacement canonical artifacts must be explicitly named and reflected in `CONTEXT.md` addenda and `LAB_NOTEBOOK.md`.

## Outcome criteria
- Success: the manuscript has a stable final angle (“TabPFN-class prediction + stronger integrated interpretability”), every part of that angle maps to named artifacts, and the next iteration can focus only on the minimal missing ablations / case-study packaging
- Mixed evidence: the benchmark claim is now stable, but the interpretability-advantage package or NHANES packaging still lacks enough direct evidence for manuscript-ready wording
- Failure: the pipeline still cannot cleanly support the TabPFN-class framing, or the interpretability advantage remains mostly narrative rather than artifact-backed
