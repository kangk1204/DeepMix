from __future__ import annotations

from deepmix.utils.tabular import resolve_tabpfn_subsample, tabpfn_default_context_limit


def test_tabpfn_context_limit_is_version_aware() -> None:
    assert tabpfn_default_context_limit("6.4.1") == 50_000
    assert tabpfn_default_context_limit("2.0.0") == 8_000


def test_resolve_tabpfn_subsample_records_reproducibility_metadata() -> None:
    n_fit, meta = resolve_tabpfn_subsample(60_000, "auto", version="6.4.1")

    assert n_fit == 50_000
    assert meta["package_version"] == "6.4.1"
    assert meta["context_policy"] == "auto"
    assert meta["n_train_rows"] == 60_000
    assert meta["n_context_rows"] == 50_000

    n_fit_all, meta_all = resolve_tabpfn_subsample(123, 0, version="6.4.1")
    assert n_fit_all == 123
    assert meta_all["context_policy"] == "all_rows"
