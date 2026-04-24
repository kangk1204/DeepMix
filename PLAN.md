# Current Plan

## Change log
- Iter 1: initial plan seeded from the user's request and a bootstrap audit of the current repo, scripts, results, and manuscript-facing files
- Iter 1 update: canonical benchmark artifact map re-confirmed against `results/full_bench_v9/*.json`; stale copied report text repaired by regenerating `results/SOTA_REPORT_V9_FINAL.md` from current paired/biostat outputs; next loop should focus on remaining manuscript-package gaps rather than benchmark version drift
- Iter 1 strategy update: final paper angle narrowed to “TabPFN-class predictive performance plus stronger integrated interpretability”; future work should support that claim directly instead of chasing raw predictor-SOTA wording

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
4. Identify the minimal missing ablations needed to show predictive retention while the interpretation stack is added. This is now the top unresolved technical gap.
5. Decide whether NHANES case-study packaging needs a targeted rerun or a narrower manuscript claim, then capture exact figure/table source commands.
6. Draft `outputs/manuscript/` around the final strategic angle rather than around benchmark-rank marketing.
7. Run an adversarial review focused on the two failure modes most likely to get rejected:
   - overclaiming predictor superiority over TabPFN
   - calling interpretability “superior” without direct evidence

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
