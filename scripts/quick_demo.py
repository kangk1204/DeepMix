"""
Quick 60-second demo of DeepMix SOTA on synthetic NHANES-like data.

Run:  python scripts/quick_demo.py
"""
from __future__ import annotations

import numpy as np

from deepmix.api import DeepMixSOTA
from deepmix.benchmark.nhanes_like import NhanesLikeConfig, simulate_nhanes_like
from deepmix.utils.reproducibility import seed_everything


def main() -> None:
    seed_everything(0)
    data = simulate_nhanes_like(NhanesLikeConfig(n=1500, p=15, q=4, n_active=5, seed=0))
    tr, te = data["train"], data["test"]

    print("=" * 70)
    print("DeepMix SOTA Demo")
    print("=" * 70)
    print(f"Data: n={len(tr['y'])+len(te['y'])}, p={tr['X'].shape[1]}, q={tr['C'].shape[1]}")
    print(f"True active: {data['truth']['active_idx']}")
    print()

    sota = DeepMixSOTA(n_members=3, epochs=200, device="cuda")
    sota.fit(tr["X"].astype(np.float32), tr["y"].astype(np.float32), tr["C"].astype(np.float32))

    y_pred, lo, hi = sota.predict(te["X"], te["C"], return_interval=True)
    rmse = float(np.sqrt(np.mean((y_pred - te["y"]) ** 2)))
    coverage = float(np.mean((te["y"] >= lo) & (te["y"] <= hi)))

    w = sota.mixture_weights()

    print("-" * 70)
    print(f"Prediction: RMSE = {rmse:.3f}")
    print(f"90% conformal interval coverage: {coverage:.3f} (target 0.90)")
    print()
    print(f"Feature selection:")
    for j, n_gate in enumerate(w["gate_mean"]):
        active_marker = " [ACTIVE]" if j in data["truth"]["active_idx"] else ""
        selected_marker = " ←selected" if w["selected"][j] else ""
        print(f"  X{j:02d}: gate={n_gate:.3f}  freq={w['selection_freq'][j]:.2f}"
              f"{active_marker}{selected_marker}")

    print()
    print(f"Total selected: {int(w['selected'].sum())} / {len(w['gate_mean'])}")
    tp = sum(1 for j in range(len(w["gate_mean"])) if w["selected"][j] and j in data["truth"]["active_idx"])
    fp = int(w["selected"].sum()) - tp
    fn = sum(1 for j in data["truth"]["active_idx"] if not w["selected"][j])
    print(f"TP={tp}  FP={fp}  FN={fn}")


if __name__ == "__main__":
    main()
