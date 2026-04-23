#!/usr/bin/env bash
# Supplementary benchmark: new datasets NOT covered by v6 main run.
# Run after v6 completes.
set -euo pipefail

export PYTHONUNBUFFERED=1 SCIPY_ARRAY_API=1

mkdir -p results/full_bench_v6_extra
python -u scripts/run_full_benchmark.py \
    --seeds 0,1,2 \
    --epochs 200 \
    --device cuda \
    --suite nhanes_like,nhanes_real \
    --scenarios very_highdim,small_n,noisy \
    --nhanes_outcomes waist,weight,arm_circumference \
    --out results/full_bench_v6_extra 2>&1 | tee results/full_bench_v6_extra/bench.log
