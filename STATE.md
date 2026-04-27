# State

Current iteration: 2
Current phase: 5-MixtureExplanation API and interpretability SOTA wrapper implemented
Last updated: 2026-04-27T00:00:00+09:00

## Summary of where things stand
Iteration 1 finished the benchmark-sync work and the v10 precision benchmark completed (6178 / 6400 rows, 3.47% R-bridge failures). Iteration 2 then landed the ultra-precise code-review fixes described in `LAB_NOTEBOOK.md`; v10 numerics remain usable but should still be flagged "pre-fix" until a v11 refresh absorbs the B1/B3 corrections. A new interpretability benchmark layer has now been added in `scripts/interpretability_benchmark.py`, with outputs under `results/interpretability_benchmark/`. The implementation plan's first structural step is also landed: `DeepMixSOTA.explain_mixture()` now returns a JSON-ready environmental-mixture explanation object, backed by `deepmix/analysis/mixture_explanation.py`, and `scripts/run_interpretability_sota.py` regenerates a manuscript-facing interpretability SOTA package under `results/interpretability_sota/`. Key DeepMix-ICL readout remains active-recovery F1 0.850 ± 0.152 and AUROC-selection 0.971 ± 0.053 (n=70), interaction AUROC 0.970 ± 0.028 and AUPRC 0.585 ± 0.272 (n=4), but psi 95% CI coverage only 0.333 (n=12), so psi uncertainty calibration remains the next technical target.

## What to do on resume
1. Use the new interpretability package as the direct artifact backing any "stronger integrated interpretability" wording:
   - `results/interpretability_benchmark/interpretability_rows.json`
   - `results/interpretability_benchmark/interpretability_summary.json`
   - `results/interpretability_benchmark/INTERPRETABILITY_BENCHMARK.md`
   - `results/interpretability_benchmark/INTERPRETABILITY_BENCHMARK.source`
2. Confirm regression tests still green:
   ```bash
   pytest -q tests/test_review_fixes_2026_04_25.py tests/test_benchmark.py \
          tests/test_analysis.py tests/test_robustness_guards.py \
          tests/test_selection_utils.py tests/test_api.py
   ```
3. Decide whether to schedule a v11 benchmark refresh that absorbs the B1
   selection-metric fix and the B3 MLP/FT-Transformer val-based early-stop.
   The refresh should reuse the same `scripts/run_full_benchmark.py` invocation
   recorded in Iteration 1's reproduction block, only with `--out
   results/full_bench_v11_postreview` and a new tmux session.
4. Until the v11 refresh runs, manuscript-facing wording must flag the v10
   numbers as "pre-fix": the predictive RMSE/Wilcoxon/Nemenyi outputs are
   numerically correct, but the F1 and MLP/FT-Transformer RMSE columns will
   shift slightly when the fixes propagate.

See the latest Iteration 2 entry in `LAB_NOTEBOOK.md` for the full defect
inventory and per-fix file pointers.
