# State

Current iteration: 1
Current phase: 4-Benchmark narrative synchronized
Last updated: 2026-04-24T01:22:00+09:00

## Summary of where things stand
Iteration 1 re-confirmed the canonical artifact map and repaired the benchmark-facing narrative drift. `results/full_bench_v9/{results.json,paired_stats.json,biostat_stats.json}` remain the benchmark authority, publication tables were re-verified from those JSON files, and `results/SOTA_REPORT_V9_FINAL.md` was regenerated so it no longer points at `full_bench_v6` or a copied `N=17` Nemenyi sentence. The highest-priority remaining gaps are now manuscript-package completeness (ablation support, NHANES case-study packaging, and explicit figure/table source mapping), not benchmark version ambiguity.

## What to do on resume
Resume from manuscript-package triage: keep the v9 benchmark artifacts frozen, then decide whether the next iteration should (a) narrow claims around missing ablation / NHANES packaging or (b) run targeted supporting analyses to close those gaps before drafting `outputs/manuscript/`.

See the latest Iteration 1 entry in `LAB_NOTEBOOK.md` for commands and evidence.
