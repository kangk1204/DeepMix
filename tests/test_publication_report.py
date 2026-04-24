"""Smoke test for publication_report end-to-end."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from deepmix.api import DeepMixSOTA


def test_publication_report_smoke(tmp_path):
    rng = np.random.default_rng(0)
    n, p, q = 400, 6, 2
    X = rng.normal(size=(n, p)).astype(np.float32)
    C = rng.normal(size=(n, q)).astype(np.float32)
    Y = (0.5 * X[:, 0] - 0.3 * X[:, 2] + rng.normal(scale=0.5, size=n)).astype(np.float32)

    sota = DeepMixSOTA(
        n_members=2,
        epochs=30,
        device="cpu",
        trainer_kwargs={"lr": 2e-3, "batch_size": 64, "amp": False, "use_swa": False, "mixup_alpha": 0.0},
    )
    sota.fit(X[:300], Y[:300], C[:300])

    out = sota.publication_report(
        X[300:], Y[300:], C[300:],
        names=[f"exposure_{i}" for i in range(p)],
        outdir=str(tmp_path / "report"),
        top_k=3,
        top_pairs=2,
        n_permutations=5,
    )
    report_dir = Path(out["outdir"])
    # Required artifacts
    assert (report_dir / "pip_bar.png").exists()
    assert (report_dir / "dose_response.png").exists()
    assert (report_dir / "summary_table.tex").exists()
    assert (report_dir / "insight_cards.md").exists()
    assert (report_dir / "insight_cards.json").exists()
    assert (report_dir / "report.json").exists()
