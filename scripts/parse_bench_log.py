"""Parse bench.log (from a timed-out benchmark run) into structured JSON."""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

PATTERN = re.compile(
    r"\[\s*\d+/\d+\]\s+(?P<scen>\S+)\s+seed=(?P<seed>\d+)\s+(?P<method>\S+)\s+"
    r"RMSE=(?P<rmse>[\d.]+)\s+R2=(?P<r2>[\d.-]+)\s+F1=(?P<f1>[\d.]+)\s+Spec=(?P<spec>[\d.]+)\s+AUROC=(?P<auroc>[\d.]+)\s+t=(?P<time>[\d.]+)s"
)


def parse(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text().splitlines():
        m = PATTERN.search(line)
        if m:
            rows.append(
                {
                    "scenario": m.group("scen"),
                    "seed": int(m.group("seed")),
                    "name": m.group("method"),
                    "prediction": {"rmse": float(m.group("rmse")), "r2": float(m.group("r2"))},
                    "selection": {
                        "f1": float(m.group("f1")),
                        "specificity": float(m.group("spec")),
                        "auroc_selection": float(m.group("auroc")),
                    },
                    "compute": {"train_time_sec": float(m.group("time"))},
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log_path", type=str)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    log = Path(args.log_path)
    rows = parse(log)
    print(f"Parsed {len(rows)} rows")

    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2))
        print(f"Saved: {args.out}")

    # Summarize
    agg: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        agg[r["scenario"]][r["name"]].append(r)

    for scen, methods in agg.items():
        print(f"\n=== {scen} ({max(len(rs) for rs in methods.values())} seeds) ===")
        ranked = sorted(methods.items(), key=lambda kv: np.mean([r["prediction"]["rmse"] for r in kv[1]]))
        print(f"{'Method':<20} {'RMSE':>7} {'R²':>7} {'F1':>6} {'AUROC':>6} {'n':>3}")
        for m, rs in ranked:
            rmse = np.mean([r["prediction"]["rmse"] for r in rs])
            r2 = np.mean([r["prediction"]["r2"] for r in rs])
            f1 = np.mean([r["selection"]["f1"] for r in rs])
            auroc = np.mean([r["selection"]["auroc_selection"] for r in rs])
            mark = " ⭐" if "deepmix" in m else ""
            print(f"{m+mark:<20} {rmse:>7.3f} {r2:>7.3f} {f1:>6.3f} {auroc:>6.3f} {len(rs):>3}")


if __name__ == "__main__":
    main()
