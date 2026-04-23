"""
Merge v6 and v6_extra results into a unified benchmark (17 datasets × 3 seeds).
Runs summary + stats + publication tables + final report on the merged data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v6", default="results/full_bench_v6")
    ap.add_argument("--extra", default="results/full_bench_v6_extra")
    ap.add_argument("--out", default="results/full_bench_merged")
    args = ap.parse_args()

    v6 = Path(args.v6)
    extra = Path(args.extra)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows6 = json.loads((v6 / "results.json").read_text())
    rows_e = json.loads((extra / "results.json").read_text())

    merged = rows6 + rows_e
    (out / "results.json").write_text(json.dumps(merged, indent=2))
    print(f"Merged: v6={len(rows6)} + extra={len(rows_e)} = {len(merged)} evaluations")

    # Count unique
    ds_set = {(r["suite"], r["dataset"]) for r in merged}
    m_set = {r["name"] for r in merged}
    s_set = {int(r["seed"]) for r in merged}
    print(f"Datasets: {len(ds_set)} ({sorted(ds_set)})")
    print(f"Methods:  {len(m_set)}")
    print(f"Seeds:    {sorted(s_set)}")
    print(f"Written: {out/'results.json'}")


if __name__ == "__main__":
    main()
