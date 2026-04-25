# State

Current iteration: 2
Current phase: 3-Code-review fixes landed; v10 numerics intact but pre-fix
Last updated: 2026-04-25T23:30:00+09:00

## Summary of where things stand
Iteration 1 finished the benchmark-sync work and the v10 precision benchmark completed (6178 / 6400 rows, 3.47% R-bridge failures). Iteration 2 (today) is the ultra-precise code review the user authorized: seven defects were fixed (B1 selection_metrics, B2 TabPFN-hybrid conformal sigma symmetry, B3 MLP/FT-Transformer val-based early-stop, B7 dose_response key naming, B8 nhanes_like leakage, C1 per-feature permutation, C3/C4 report provenance + WQS surrogate caveat). Five regression tests were added in `tests/test_review_fixes_2026_04_25.py`. The v10 numerics are still usable but should be flagged "pre-fix" in the Methods section; a v11 refresh is what will absorb the F1 (B1) and MLP/FT-Transformer RMSE (B3) corrections.

## What to do on resume
1. Confirm regression tests still green:
   ```bash
   pytest -q tests/test_review_fixes_2026_04_25.py tests/test_benchmark.py \
          tests/test_analysis.py tests/test_robustness_guards.py \
          tests/test_selection_utils.py tests/test_api.py
   ```
2. Decide whether to schedule a v11 benchmark refresh that absorbs the B1
   selection-metric fix and the B3 MLP/FT-Transformer val-based early-stop.
   The refresh should reuse the same `scripts/run_full_benchmark.py` invocation
   recorded in Iteration 1's reproduction block, only with `--out
   results/full_bench_v11_postreview` and a new tmux session.
3. Until the v11 refresh runs, manuscript-facing wording must flag the v10
   numbers as "pre-fix": the predictive RMSE/Wilcoxon/Nemenyi outputs are
   numerically correct, but the F1 and MLP/FT-Transformer RMSE columns will
   shift slightly when the fixes propagate.

See the latest Iteration 2 entry in `LAB_NOTEBOOK.md` for the full defect
inventory and per-fix file pointers.
