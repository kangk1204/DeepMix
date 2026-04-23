"""
NHANES real data analysis using DeepMix.

Loads pre-downloaded XPT files from 07_DeepMix/data/nhanes_raw,
trains DeepMix with blood metal exposures, and produces:
  - Mixture weights plot
  - Dose-response curves per exposure
  - Overall mixture effect

Usage:
  python scripts/run_nhanes.py [--outcome bmi] [--output results/nhanes]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))

from deepmix import DeepMix
from deepmix.analysis import (
    dose_response_single,
    get_mixture_weights,
    overall_mixture_effect,
)
from deepmix.data.nhanes import load_nhanes
from deepmix.training import DeepMixTrainer
from deepmix.utils.reproducibility import seed_everything
from deepmix.utils.visualization import (
    plot_dose_response,
    plot_gate_distribution,
    plot_mixture_weights,
    plot_overall_effect,
    plot_training_history,
)


def main():
    parser = argparse.ArgumentParser(description="DeepMix NHANES analysis")
    parser.add_argument("--outcome", default="bmi", choices=["bmi", "cholesterol", "hba1c"])
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir",
                        default=str(Path(__file__).parents[2] / "07_DeepMix" / "data" / "nhanes_raw"))
    parser.add_argument("--output", default="results/nhanes")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading NHANES data (outcome={args.outcome})...")
    try:
        nhanes = load_nhanes(
            outcome=args.outcome,
            data_dir=args.data_dir,
            standardize=True,
        )
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Make sure NHANES XPT files are in 07_DeepMix/data/nhanes_raw/")
        return

    X, Y, C, W = nhanes["X"], nhanes["Y"], nhanes["C"], nhanes["W"]
    names = nhanes["names"]
    print(f"  n={nhanes['n']}, p={nhanes['p']}, q={nhanes['q']}")
    print(f"  Exposures: {names}")

    # Build and train model
    model = DeepMix(
        p=nhanes["p"],
        q=nhanes["q"],
        d_embed=16,
        subnet_hidden=32,
        n_heads=2,
        d_out=32,
        interaction_dropout=0.3,
        gate_temperature=0.1,
        gate_init_mean=0.0,
        task="regression",
    )

    trainer = DeepMixTrainer(
        model,
        epochs=args.epochs,
        lr=1e-3,
        batch_size=128,
        early_stopping_patience=20,
        scheduler_kwargs={
            "lambda_max": 0.10, "beta_init": 0.3, "beta_final": 0.1,
            "warmup_frac": 0.20, "select_frac": 0.60,
            "temp_init": 1.0, "temp_final": 0.05,
        },
        gamma=0.3,
        verbose=args.verbose,
    )

    print(f"Training DeepMix ({args.epochs} epochs)...")
    trainer.fit(X, Y, C, sample_weights=W)

    # --- Analysis ---
    print("\nPost-training analysis...")

    # 1. Mixture weights
    mw = get_mixture_weights(model, exposure_names=names)
    print(f"Selected exposures: {[names[i] for i, s in enumerate(mw['selected']) if s >= 0.5]}")
    print(f"Gates: {dict(zip(names, mw['gates'].round(3)))}")

    fig = plot_mixture_weights(mw, title=f"Mixture Weights — {args.outcome.upper()}")
    fig.savefig(out_dir / "mixture_weights.png", dpi=150, bbox_inches="tight")
    print(f"  Saved: {out_dir}/mixture_weights.png")

    # 2. Gate distribution
    fig = plot_gate_distribution(mw["gates"], names=names)
    fig.savefig(out_dir / "gate_distribution.png", dpi=150, bbox_inches="tight")

    # 3. Dose-response curves
    for idx, name in enumerate(names):
        dr = dose_response_single(model, X, idx, C=C, grid_points=50, n_mc_dropout=50)
        fig = plot_dose_response(dr, exposure_name=name, outcome_name=args.outcome)
        fig.savefig(out_dir / f"dose_response_{name}.png", dpi=150, bbox_inches="tight")
    print(f"  Saved dose-response curves for {len(names)} exposures")

    # 4. Overall mixture effect
    oe = overall_mixture_effect(model, X, C=C, n_bootstrap=200, seed=args.seed)
    print(f"  ΔY (25th → 75th pct all exposures) = {oe['delta_y'][-1]:.4f}")
    fig = plot_overall_effect(oe)
    fig.savefig(out_dir / "overall_mixture_effect.png", dpi=150, bbox_inches="tight")

    # 5. Training history
    fig = plot_training_history(trainer.history)
    fig.savefig(out_dir / "training_history.png", dpi=150, bbox_inches="tight")

    print(f"\nAll outputs saved to: {out_dir}/")


if __name__ == "__main__":
    main()
