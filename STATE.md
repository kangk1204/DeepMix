# State

Current iteration: 1
Current phase: 2-Precision full benchmark running
Last updated: 2026-04-24T11:45:00+09:00

## Summary of where things stand
Iteration 1 fixed the benchmark-sync drift and then re-centered the manuscript strategy on the stronger claim shape: DeepMix-ICL as a TabPFN-class predictor with a richer integrated interpretation stack. The user then requested a higher-precision full benchmark refresh and allowed multi-day runtime. A new 10-seed, 20-dataset, 32-method benchmark is now running under tmux session `deepmix_v10_precision`, writing incremental checkpoints to `results/full_bench_v10_precision/`. A second tmux session, `deepmix_v10_postprocess`, waits for `run_metadata.json` to mark completion and will then regenerate summary, paired statistics, biostatistics, publication tables, and `results/SOTA_REPORT_V10_PRECISION.md`.

## What to do on resume
First check benchmark progress:

```bash
tmux has-session -t deepmix_v10_precision
python -c "import json; m=json.load(open('results/full_bench_v10_precision/run_metadata.json')); print(m)"
tail -n 40 results/full_bench_v10_precision/postprocess.log
```

If `results/full_bench_v10_precision/run_metadata.json` has non-null `finished_at` and `postprocess_metadata.json` exists, review the regenerated `results/SOTA_REPORT_V10_PRECISION.md`, verify claim language against `paired_stats.json` and `biostat_stats.json`, then decide whether to promote v10 as the new canonical benchmark. If the long run is still active, leave it running and do not promote partial results. The pre-existing ablation/NHANES/manuscript packaging gaps remain open after the benchmark refresh.

See the latest Iteration 1 entry in `LAB_NOTEBOOK.md` for commands and evidence.
