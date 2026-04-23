"""
Interaction-recovery ground-truth study.

Measures whether each method correctly identifies the true pairwise
interactions encoded in the simulated DGP. Uses Friedman's H-statistic:

    H²(i, j) = Var_{x_i, x_j}[ f(x_i,x_j) − f_i(x_i) − f_j(x_j) + f_0 ]
               / Var_{x_i, x_j}[ f(x_i,x_j) ]

where f_i(x_i) and f_j(x_j) are partial-dependence marginals on a grid with
all other features fixed at the median, and f_0 is the grand mean. H² ∈
[0, 1]; large H² ⇒ feature pair cannot be decomposed additively ⇒ strong
interaction.

Ground truth: ``simulate_nhanes_like`` stores ``truth["interaction_pairs"]``
and ``truth["interaction_thetas"]``; we treat the set of pairs as the
positive class and every other pair as the negative class.

Methods benchmarked (evaluated as scalar interaction score per pair):

  deepmix_icl      — TabPFN bag (faithful to deployed predictor)
  plain_tabpfn     — bagged TabPFN without DeepMix overlay
  bkmr_surrogate   — GP-ARD (should detect smooth interactions)
  qgcomp           — linear on quantized X (interactions miss by design)
  random_forest    — tree-based, naturally captures interactions

Output per (method × scenario × seed):
  Ranked list of pair scores, AUROC / F1 at top-k-as-truth threshold.
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("SCIPY_ARRAY_API", "1")
warnings.filterwarnings("ignore")

import numpy as np
from itertools import combinations
from scipy import stats

from deepmix.api import DeepMixSOTA
from deepmix.benchmark.baselines import fit_baseline
from deepmix.benchmark.nhanes_like import NhanesLikeConfig, simulate_nhanes_like


# ── H-statistic computation (generic predict_fn) ──────────────────────────


def h_statistic(
    predict_fn,
    X: np.ndarray,
    C: np.ndarray | None,
    i: int,
    j: int,
    grid_size: int = 8,
) -> float:
    """Friedman's H² for feature pair (i, j), computed on a grid of size
    ``grid_size²`` with every other feature fixed at its median and C held
    at its median row. Returns 0 if Var(f_grid) is too small to avoid
    numerical blow-up.
    """
    n, p = X.shape
    if i == j or i >= p or j >= p:
        return 0.0
    x_ref = np.median(X, axis=0)
    gi = np.linspace(np.quantile(X[:, i], 0.02), np.quantile(X[:, i], 0.98), grid_size)
    gj = np.linspace(np.quantile(X[:, j], 0.02), np.quantile(X[:, j], 0.98), grid_size)
    GI, GJ = np.meshgrid(gi, gj, indexing="ij")
    npts = grid_size * grid_size
    X_grid = np.tile(x_ref, (npts, 1)).astype(np.float32)
    X_grid[:, i] = GI.reshape(-1)
    X_grid[:, j] = GJ.reshape(-1)

    C_grid: np.ndarray | None = None
    if C is not None and C.size > 0:
        c_med = np.median(C, axis=0, keepdims=True)
        C_grid = np.tile(c_med, (npts, 1)).astype(np.float32)

    y_full = predict_fn(X_grid, C_grid).reshape(grid_size, grid_size)

    # Marginals (partial dependencies) on the SAME grid:
    y_i = y_full.mean(axis=1, keepdims=True)  # (g, 1) mean over j
    y_j = y_full.mean(axis=0, keepdims=True)  # (1, g) mean over i
    y_0 = float(y_full.mean())

    inter = y_full - y_i - y_j + y_0
    v_inter = float(np.var(inter))
    v_full = float(np.var(y_full) + 1e-12)
    return v_inter / v_full


# ── Per-method predict functions ──────────────────────────────────────────


def _predict_fn_tabpfn_bag(bag):
    def _f(Xq, Cq):
        if Cq is not None and Cq.size > 0:
            XC = np.concatenate([Xq, Cq], axis=1).astype(np.float32)
        else:
            XC = Xq.astype(np.float32)
        preds = [m.predict(XC) for m in bag]
        return np.mean(np.stack(preds, 0), axis=0)
    return _f


def fit_plain_tabpfn_bag(X, y, C, n_members=1, subsample=8000, device: str = "cuda"):
    import torch
    from tabpfn import TabPFNRegressor

    if C is not None and C.size > 0:
        XC = np.concatenate([X, C], axis=1).astype(np.float32)
    else:
        XC = X.astype(np.float32)
    n = len(y)
    n_fit = min(n, subsample)
    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    bag = []
    for m in range(n_members):
        rng = np.random.default_rng(1000 + m)
        idx = rng.choice(n, size=n_fit, replace=False) if n > n_fit else np.arange(n)
        model = TabPFNRegressor(device=dev, ignore_pretraining_limits=True, random_state=m)
        model.fit(XC[idx], y[idx].astype(float))
        bag.append(model)
    return bag


# ── Per-method "score all pairs" runner ───────────────────────────────────


def score_all_pairs_tabpfn(X, y, C, X_eval, C_eval):
    # Match DeepMix-ICL's tabpfn_n_members=1 for fair comparison — if the
    # bag size differs, observed AUROC differences confound "DeepMix overlay
    # effect" with "bag variance reduction." Keep these equal.
    bag = fit_plain_tabpfn_bag(X, y, C, n_members=1)
    pf = _predict_fn_tabpfn_bag(bag)
    p = X.shape[1]
    scores = {}
    for i, j in combinations(range(p), 2):
        scores[(i, j)] = h_statistic(pf, X_eval, C_eval, i, j)
    return scores


def score_all_pairs_deepmix_icl(X, y, C, X_eval, C_eval, device: str = "cuda"):
    import torch
    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    sota = DeepMixSOTA(
        backend="tabpfn_hybrid", n_members=2, tabpfn_n_members=1,
        epochs=30, device=dev,
        trainer_kwargs={"amp": dev == "cuda", "batch_size": min(128, max(16, len(y) // 8)),
                        "use_swa": False, "early_stopping_patience": 4},
    )
    sota.fit(X.astype(np.float32), y.astype(np.float32), C.astype(np.float32))
    pf = lambda Xq, Cq: sota._tabpfn_predict(Xq, Cq)[0]  # TabPFN bag mean
    p = X.shape[1]
    scores = {}
    for i, j in combinations(range(p), 2):
        scores[(i, j)] = h_statistic(pf, X_eval, C_eval, i, j)
    return scores


def score_all_pairs_sklearn_like(name, X, y, C, X_eval, C_eval):
    r = fit_baseline(name, X, y, C)
    pf = lambda Xq, Cq: r.predict_fn(Xq, Cq)
    p = X.shape[1]
    scores = {}
    for i, j in combinations(range(p), 2):
        scores[(i, j)] = h_statistic(pf, X_eval, C_eval, i, j)
    return scores


# ── Evaluation: F1/AUROC of ranked pairs vs ground truth ──────────────────


def eval_scores(scores: dict[tuple[int, int], float], true_pairs: list[tuple[int, int]]) -> dict:
    p = max(max(i, j) for i, j in scores) + 1
    true_set = set((min(a, b), max(a, b)) for a, b in true_pairs)
    n_true = len(true_set)
    all_pairs = list(scores.keys())
    s_values = np.array([scores[k] for k in all_pairs])
    labels = np.array([1 if (min(a, b), max(a, b)) in true_set else 0 for a, b in all_pairs])

    # AUROC (if both classes present)
    try:
        from sklearn.metrics import roc_auc_score
        auroc = float(roc_auc_score(labels, s_values)) if labels.sum() > 0 and labels.sum() < len(labels) else float("nan")
    except Exception:
        auroc = float("nan")

    # Top-k (k = n_true) precision
    order = np.argsort(-s_values)
    topk = order[:n_true] if n_true > 0 else []
    top_k_precision = float(labels[topk].mean()) if len(topk) > 0 else float("nan")

    # F1 at top-k threshold
    pred = np.zeros_like(labels)
    pred[topk] = 1
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)

    return {
        "auroc": auroc,
        "top_k_precision": top_k_precision,
        "f1": float(f1),
        "n_true": int(n_true),
        "n_pairs": int(len(all_pairs)),
    }


# ── Main run loop ─────────────────────────────────────────────────────────


def run(seeds, scenarios, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    methods = {
        "deepmix_icl": score_all_pairs_deepmix_icl,
        "plain_tabpfn": lambda X, y, C, Xe, Ce: score_all_pairs_tabpfn(X, y, C, Xe, Ce),
        "bkmr_surrogate": lambda X, y, C, Xe, Ce: score_all_pairs_sklearn_like("bkmr", X, y, C, Xe, Ce),
        "qgcomp": lambda X, y, C, Xe, Ce: score_all_pairs_sklearn_like("qgcomp", X, y, C, Xe, Ce),
        "random_forest": lambda X, y, C, Xe, Ce: score_all_pairs_sklearn_like("random_forest", X, y, C, Xe, Ce),
    }

    for scen_name, scen_cfg in scenarios:
        for seed in seeds:
            print(f"\n>>> scenario={scen_name} seed={seed}")
            data = simulate_nhanes_like(NhanesLikeConfig(seed=seed, **scen_cfg))
            tr, te = data["train"], data["test"]
            true_pairs = data["truth"].get("interaction_pairs", [])
            if not true_pairs:
                print(f"  no interaction_pairs in truth; skipping")
                continue
            X, y, C = (tr["X"].astype(np.float32), tr["y"].astype(np.float32),
                       tr["C"].astype(np.float32))
            X_eval, C_eval = te["X"].astype(np.float32), te["C"].astype(np.float32)

            for mname, scorer in methods.items():
                try:
                    scores = scorer(X, y, C, X_eval, C_eval)
                except Exception as e:
                    print(f"  {mname:<18}: FAIL {type(e).__name__}: {str(e)[:90]}")
                    continue
                metrics = eval_scores(scores, true_pairs)
                print(f"  {mname:<18} AUROC={metrics['auroc']:.3f}  "
                      f"top-{metrics['n_true']}-prec={metrics['top_k_precision']:.3f}  "
                      f"F1={metrics['f1']:.3f}  (n_pairs={metrics['n_pairs']}, "
                      f"n_true={metrics['n_true']})")
                rows.append({
                    "scenario": scen_name, "seed": seed, "method": mname,
                    **metrics,
                    "true_pairs": [[int(a), int(b)] for a, b in true_pairs],
                    "scores": {f"{a}_{b}": float(s) for (a, b), s in scores.items()},
                })

    (out_dir / "interaction_recovery.json").write_text(json.dumps(rows, indent=2))

    # Aggregate summary per method
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for k in ("auroc", "top_k_precision", "f1"):
            v = r.get(k, float("nan"))
            if isinstance(v, float) and np.isfinite(v):
                agg[r["method"]][k].append(v)

    print(f"\n=== Interaction recovery summary (mean ± std across {len(seeds)} seeds × {len(scenarios)} scenarios) ===")
    print(f"{'Method':<20} {'AUROC':>14} {'Top-k prec':>14} {'F1':>14}")
    for m in sorted(agg.keys()):
        d = agg[m]
        def fmt(key):
            v = d.get(key, [])
            return f"{np.mean(v):.3f}±{np.std(v):.3f}" if v else "n/a"
        print(f"{m:<20} {fmt('auroc'):>14} {fmt('top_k_precision'):>14} {fmt('f1'):>14}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="results/interaction_recovery")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    # Use smaller p scenarios (fewer pairs = faster grid evaluations).
    # For p=12 → 66 pairs; p=15 → 105 pairs; p=20 → 190 pairs. Cut compute ~3×.
    scenarios = [
        ("easy", dict(n=800, p=12, q=4, n_active=4,
                     rho_within=0.45, rho_between=0.10)),
        ("hard_p15", dict(n=1000, p=15, q=4, n_active=5,
                         rho_within=0.60, rho_between=0.20)),
    ]
    run(seeds, scenarios, Path(args.out))


if __name__ == "__main__":
    main()
