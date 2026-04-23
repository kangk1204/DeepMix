"""Benchmark suite for DeepMix: baselines, metrics, and realistic exposure simulators."""

from .baselines import BASELINE_REGISTRY, fit_baseline, predict_baseline
from .metrics import (
    selection_metrics,
    regression_metrics,
    classification_metrics,
    calibration_metrics,
)
from .nhanes_like import simulate_nhanes_like
from .tabular_datasets import DATASET_REGISTRY, prepare_splits

__all__ = [
    "DATASET_REGISTRY",
    "prepare_splits",
    "BASELINE_REGISTRY",
    "fit_baseline",
    "predict_baseline",
    "selection_metrics",
    "regression_metrics",
    "classification_metrics",
    "calibration_metrics",
    "simulate_nhanes_like",
]
