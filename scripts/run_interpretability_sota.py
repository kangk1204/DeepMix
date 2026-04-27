"""Run the manuscript-facing interpretability SOTA evidence package.

This is a thin, opinionated wrapper around ``interpretability_benchmark.py``.
It uses the current project artifact map by default and writes a reproducible
JSON/Markdown package for the paper's interpretability claim.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.interpretability_benchmark import (  # noqa: E402
    rows_from_full_benchmark,
    rows_from_interaction_recovery,
    rows_from_synthetic_demo,
    rows_from_truth_recovery,
    write_outputs,
)


def _parse_csv_ints(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def _parse_csv_strings(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-bench", type=Path, default=Path("results/full_bench_v10_precision"))
    parser.add_argument("--truth-recovery", type=Path, default=Path("results/truth_recovery"))
    parser.add_argument("--interaction-recovery", type=Path, default=Path("results/interaction_recovery"))
    parser.add_argument("--out", type=Path, default=Path("results/interpretability_sota"))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--scenarios", default="easy,hard")
    parser.add_argument("--no-synthetic-demo", action="store_true")
    args = parser.parse_args()

    rows = []
    if args.full_bench.exists():
        rows.extend(rows_from_full_benchmark(args.full_bench))
    if args.truth_recovery.exists():
        rows.extend(rows_from_truth_recovery(args.truth_recovery))
    if args.interaction_recovery.exists():
        rows.extend(rows_from_interaction_recovery(args.interaction_recovery))
    if not args.no_synthetic_demo:
        rows.extend(rows_from_synthetic_demo(_parse_csv_ints(args.seeds), _parse_csv_strings(args.scenarios)))
    if not rows:
        raise SystemExit("No interpretability rows were produced from the configured artifacts.")

    command = "python " + " ".join(shlex.quote(arg) for arg in sys.argv)
    paths = write_outputs(rows, args.out, command=command)
    print(f"Wrote {len(rows)} interpretability SOTA metric rows")
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
