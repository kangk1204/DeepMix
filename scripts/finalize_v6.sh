#!/usr/bin/env bash
# Post-v6 finalization: summarize → paired stats → publication tables → final report.
set -euo pipefail

export PYTHONUNBUFFERED=1 SCIPY_ARRAY_API=1
IN=${1:-results/full_bench_v6}
OUT=${2:-results/SOTA_REPORT_FINAL_V2.md}

echo "=== Step 1/4: Summarize v6 ==="
python scripts/summarize_full_bench.py --in "$IN"

echo ""
echo "=== Step 2/4: Paired Wilcoxon + Friedman ==="
python scripts/paired_stats.py --in "$IN" --reference deepmix_icl --alpha 0.05

echo ""
echo "=== Step 3/4: Publication tables ==="
python scripts/publication_tables.py --in "$IN"

echo ""
echo "=== Step 4/4: Final SOTA report ==="
python scripts/generate_final_report.py --in "$IN" --out "$OUT"

echo ""
echo "==========================================="
echo "Done. Artifacts:"
echo "  $IN/SUMMARY.md"
echo "  $IN/paired_stats.json"
echo "  $IN/PUBLICATION_TABLE_{1,2,3}_*.{md,tex}"
echo "  $OUT"
echo "==========================================="
