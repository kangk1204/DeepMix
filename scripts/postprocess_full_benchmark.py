"""Wait for a full benchmark run and regenerate derived artifacts."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_metadata(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def is_finished(metadata: dict) -> bool:
    return bool(metadata.get("finished_at"))


def wait_for_benchmark(inp: Path, poll_seconds: int) -> dict:
    metadata_path = inp / "run_metadata.json"
    while True:
        metadata = load_metadata(metadata_path)
        if is_finished(metadata):
            return metadata
        processed = metadata.get("processed_evaluations", 0)
        total = metadata.get("total_evaluations", "?")
        print(f"[{utc_now_iso()}] waiting: {processed}/{total} evaluations processed", flush=True)
        time.sleep(poll_seconds)


def run_step(cmd: list[str]) -> None:
    print(f"[{utc_now_iso()}] RUN {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", default="results/full_bench_v10_precision")
    parser.add_argument("--report-out", default="results/SOTA_REPORT_V10_PRECISION.md")
    parser.add_argument("--reference", default="deepmix_icl")
    parser.add_argument("--alpha", default="0.05")
    parser.add_argument("--date", default=None)
    parser.add_argument("--benchmark-epochs", default="200")
    parser.add_argument("--display-in", default=None)
    parser.add_argument("--display-out", default=None)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=300)
    args = parser.parse_args()

    inp = Path(args.inp)
    if args.wait:
        final_metadata = wait_for_benchmark(inp, args.poll_seconds)
    else:
        final_metadata = load_metadata(inp / "run_metadata.json")
        if not is_finished(final_metadata):
            raise SystemExit(f"{inp/'run_metadata.json'} is not marked finished")

    results_path = inp / "results.json"
    if not results_path.exists():
        raise SystemExit(f"missing {results_path}")

    run_step([sys.executable, "scripts/summarize_full_bench.py", "--in", inp.as_posix()])
    run_step([
        sys.executable,
        "scripts/paired_stats.py",
        "--in",
        inp.as_posix(),
        "--reference",
        args.reference,
        "--alpha",
        args.alpha,
    ])
    run_step([
        sys.executable,
        "scripts/biostat_stats.py",
        "--in",
        inp.as_posix(),
        "--reference",
        args.reference,
    ])
    run_step([sys.executable, "scripts/publication_tables.py", "--in", inp.as_posix()])

    report_cmd = [
        sys.executable,
        "scripts/generate_final_report.py",
        "--in",
        inp.as_posix(),
        "--out",
        args.report_out,
        "--benchmark-epochs",
        args.benchmark_epochs,
    ]
    if args.date:
        report_cmd.extend(["--date", args.date])
    if args.display_in:
        report_cmd.extend(["--display-in", args.display_in])
    if args.display_out:
        report_cmd.extend(["--display-out", args.display_out])
    run_step(report_cmd)

    payload = {
        "completed_at": utc_now_iso(),
        "input_dir": inp.as_posix(),
        "report_out": args.report_out,
        "benchmark_metadata": final_metadata,
    }
    (inp / "postprocess_metadata.json").write_text(json.dumps(payload, indent=2))
    print(f"[{utc_now_iso()}] postprocess complete: {args.report_out}", flush=True)


if __name__ == "__main__":
    main()
