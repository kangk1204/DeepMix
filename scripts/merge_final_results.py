"""Merge partial easy (5 seeds) + final2 (3 seeds hard/highdim/sparse) into one canonical final dataset."""
from __future__ import annotations

import json
from pathlib import Path

final1 = Path("results/nhanes_like/final/results.json")
final2 = Path("results/nhanes_like/final2/results.json")
out_dir = Path("results/nhanes_like/final_merged")
out_dir.mkdir(parents=True, exist_ok=True)

rows1 = json.loads(final1.read_text())
rows2 = json.loads(final2.read_text())

# final1 has easy (5 seeds) + partial hard (1-2 seeds)
# final2 has hard/highdim/sparse (3 seeds each)
# Keep easy from final1, and hard/highdim/sparse from final2
merged = [r for r in rows1 if r["scenario"] == "easy"]
merged += [r for r in rows2 if r["scenario"] in {"hard", "highdim", "sparse"}]

out_path = out_dir / "results.json"
out_path.write_text(json.dumps(merged, indent=2))
print(f"Merged {len(merged)} rows -> {out_path}")
