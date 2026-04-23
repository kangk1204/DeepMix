"""Tests for selection utilities."""
from __future__ import annotations

import numpy as np

from deepmix.analysis.selection_utils import (
    select_by_knee,
    select_by_threshold,
    select_by_topk,
    select_from_ensemble,
)


def test_threshold_selection():
    g = np.array([0.1, 0.6, 0.4, 0.8, 0.2])
    sel = select_by_threshold(g, 0.5)
    assert np.array_equal(sel, [0, 1, 0, 1, 0])


def test_topk_selection():
    g = np.array([0.1, 0.6, 0.4, 0.8, 0.2])
    sel = select_by_topk(g, 2)
    # top-2 are 0.8, 0.6 at indices 3, 1
    assert sel.sum() == 2
    assert sel[3] == 1 and sel[1] == 1


def test_knee_detection_bimodal():
    # Clear bimodal distribution: 3 high gates, 7 low gates
    g = np.array([0.9, 0.85, 0.92, 0.1, 0.12, 0.08, 0.09, 0.11, 0.13, 0.08])
    sel = select_by_knee(g)
    assert sel.sum() == 3
    assert np.all(sel[:3] == 1) and np.all(sel[3:] == 0)


def test_knee_respects_min_threshold():
    # All low values — nothing should be selected even though a "knee" exists
    g = np.array([0.25, 0.22, 0.20, 0.15])
    sel = select_by_knee(g, min_threshold=0.3)
    assert sel.sum() == 0


def test_ensemble_mean_and_freq():
    # 5 seeds × 5 features. Features 0,1 consistently open, 2 sometimes, 3-4 closed
    gates = np.array([
        [0.9, 0.85, 0.2, 0.1, 0.1],
        [0.85, 0.8, 0.6, 0.1, 0.1],
        [0.9, 0.85, 0.1, 0.1, 0.1],
        [0.88, 0.82, 0.7, 0.1, 0.1],
        [0.86, 0.83, 0.15, 0.1, 0.1],
    ])
    sel = select_from_ensemble(gates, strategy="mean_and_freq", mean_threshold=0.5, freq_threshold=0.6)
    # Expected: features 0 and 1 selected, 2 (marginal) not selected, 3,4 not
    assert np.array_equal(sel, [1, 1, 0, 0, 0])


def test_ensemble_knee():
    gates = np.array([[0.9, 0.85, 0.1, 0.1, 0.1] for _ in range(5)])
    sel = select_from_ensemble(gates, strategy="knee")
    assert sel.sum() == 2


def test_ensemble_topk():
    gates = np.array([[0.9, 0.85, 0.3, 0.1, 0.1] for _ in range(5)])
    sel = select_from_ensemble(gates, strategy="topk", k=3)
    assert sel.sum() == 3
    # Top3 by mean gate are idx 0, 1, 2
    assert np.array_equal(sel, [1, 1, 1, 0, 0])
