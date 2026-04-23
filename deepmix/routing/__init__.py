"""Backend routing for DeepMix ``backend="auto"`` (T3.3 MoE).

The decision rule lives here rather than inside ``DeepMixSOTA.fit`` so that
both users and tests can interrogate it independently of training.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RoutingDecision:
    """Result of :func:`route_backend`.

    Attributes
    ----------
    backend:
        Either ``"deepmix"`` (small-n expert) or ``"tabpfn_hybrid"``
        (large-n / in-context-learning expert).
    reason:
        Human-readable justification used by reporting / logging.
    n:
        Training sample size considered.
    p:
        Number of exposure features considered.
    """

    backend: str
    reason: str
    n: int
    p: int


def route_backend(
    n: int,
    p: int,
    *,
    n_small: int = 200,
    ratio_small: float = 20.0,
) -> RoutingDecision:
    """Select a DeepMix backend from (n, p).

    Heuristics (motivated by truth-recovery and v9 benchmark ablations):

    * ``n < n_small`` or ``n / p < ratio_small`` → ``"deepmix"``.
      TabPFN-v2 has a minimum useful context (~100 rows) and its mean
      shrinkage bias is most severe when n/p is small; the lighter
      DeepMix autoencoder ensemble is more stable in that regime.
    * Otherwise → ``"tabpfn_hybrid"``.
      Matches where TabPFN dominated the v9 full benchmark
      (mean rank 2.35, Nemenyi-ns vs DeepMix-ICL).
    """
    if n <= 0 or p <= 0:
        raise ValueError(f"n and p must be positive; got n={n}, p={p}")

    ratio = n / p
    if n < n_small or ratio < ratio_small:
        return RoutingDecision(
            backend="deepmix",
            reason=(
                f"small-n regime (n={n}<{n_small} or n/p={ratio:.1f}<{ratio_small}); "
                f"prefer DeepMix ensemble over TabPFN to avoid context-shrinkage bias"
            ),
            n=n,
            p=p,
        )
    return RoutingDecision(
        backend="tabpfn_hybrid",
        reason=f"large-n regime (n={n}, n/p={ratio:.1f}); prefer TabPFN in-context predictor",
        n=n,
        p=p,
    )
