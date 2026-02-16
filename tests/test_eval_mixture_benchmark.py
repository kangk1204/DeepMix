from __future__ import annotations

from pathlib import Path

from deepmix.eval.mixture_benchmark import run_mixture_benchmark


def test_run_mixture_benchmark_smoke(tmp_path: Path):
    out_path = tmp_path / "benchmark.json"
    report = run_mixture_benchmark(
        scenarios=["LM"],
        n_values=[80],
        p_values=[5],
        rho_values=[0.3],
        n_replications=1,
        k=2,
        noise_sd=1.0,
        test_frac=0.2,
        q_bins=4,
        deepmix_arch="imn",
        deepmix_epochs=2,
        deepmix_hidden_dim=16,
        deepmix_lr=1e-3,
        deepmix_batch_size=64,
        deepmix_weight_decay=0.0,
        deepmix_device="cpu",
        include_elastic_net=False,
        include_bkmr=False,
        out=out_path,
        verbose=False,
    )
    assert out_path.exists()
    assert report["config"]["scenarios"] == ["LM"]
    assert len(report["per_run"]) == 1
    assert len(report["aggregated"]) == 1
    models = report["per_run"][0]["models"]
    assert "deepmix" in models
    assert "ols" in models
    assert "qgcomp" in models
    assert "wqs" in models
    assert "prediction" in models["deepmix"]
    assert "selection" in models["deepmix"]
    assert "joint_effect" in models["deepmix"]

