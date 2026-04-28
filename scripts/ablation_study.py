"""
Ablation study for DeepMix-ICL components.

Isolates each contribution on top of plain TabPFN:

  A0  plain_tabpfn            — bagged TabPFN only (reference)
  A1  + conformal calibration — split-conformal intervals on residuals
  A2  + gate ensemble         — Hard-Concrete gate ensemble trained on same data
  A3  + stability selection   — gate_mean × selection_frequency threshold
  A4  + BH-FDR importance     — per-feature permutation-based FDR control
  A5  full DeepMix-ICL        — all of the above wrapped in DeepMixSOTA

Reports:
  RMSE         — accuracy (should be ≈ unchanged across A0..A5; they share TabPFN)
  coverage     — fraction of Y_true in predictive interval (A0 has none)
  width        — mean interval width (smaller = better given valid coverage)
  n_selected   — gates that survive the per-config selection rule
  psi_hat      — overall mixture effect estimate
  psi_CI_width — 95% CI width on ψ

Purpose: show each wrapper adds measurable capability without degrading accuracy.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import warnings
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("SCIPY_ARRAY_API", "1")
warnings.filterwarnings("ignore")

import numpy as np

from deepmix.benchmark.metrics import selection_metrics


def rmse(y, yhat):
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def run_plain_tabpfn(X, y, C, X_te, y_te, C_te, delta=0.1):
    """A0: plain TabPFN bag (no interpretation layer)."""
    from tabpfn import TabPFNRegressor

    XC = np.concatenate([X, C], axis=1).astype(np.float32)
    XC_te = np.concatenate([X_te, C_te], axis=1).astype(np.float32)

    n_fit = min(len(y), 8000)
    bag = []
    for m in range(3):
        rng_m = np.random.default_rng(1000 + m)
        idx = rng_m.choice(len(y), size=n_fit, replace=False) if len(y) > n_fit else np.arange(len(y))
        model = TabPFNRegressor(device="cpu", ignore_pretraining_limits=True, random_state=m)
        model.fit(XC[idx], y[idx].astype(float))
        bag.append(model)

    preds_te = np.mean([m.predict(XC_te) for m in bag], axis=0)
    # ψ on test set
    XC_te_shift = XC_te.copy()
    p = X.shape[1]
    XC_te_shift[:, :p] += delta
    preds_shift = np.mean([m.predict(XC_te_shift) for m in bag], axis=0)
    psi = float(np.mean(preds_shift - preds_te))
    # Bootstrap CI on ψ
    rng = np.random.default_rng(0)
    n_te = len(preds_te)
    boot = np.array([
        float(np.mean((preds_shift - preds_te)[rng.integers(0, n_te, n_te)]))
        for _ in range(100)
    ])
    return {
        "rmse": rmse(y_te, preds_te),
        "coverage": float("nan"),
        "interval_width": float("nan"),
        "n_selected": 0,  # no selection claim for plain TabPFN
        "selection_precision": float("nan"),
        "selection_recall": float("nan"),
        "selection_f1": float("nan"),
        "selection_fdr": float("nan"),
        "psi_hat": psi,
        "psi_ci_width": float(np.percentile(boot, 97.5) - np.percentile(boot, 2.5)),
    }


def run_deepmix_sota(
    X,
    y,
    C,
    X_te,
    y_te,
    C_te,
    *,
    delta: float,
    select_rule: str,
    true_active=None,
):
    """A1..A5: DeepMixSOTA in tabpfn_hybrid mode with different select rules.

    select_rule:
      "none"       — no gate threshold (A1, only conformal)
      "mean_only"  — gate_mean >= 0.4 (A2)
      "stability"  — mean >= 0.4 AND freq >= 0.5 (A3, default)
      "bh"         — BH-FDR rejected at α=0.1 on permutation p-values (A4)
      "full"       — union of stability + bh (A5)
    """
    from deepmix.api import DeepMixSOTA

    sota = DeepMixSOTA(
        backend="tabpfn_hybrid", n_members=3, tabpfn_n_members=3,
        epochs=60, device="cpu",
        trainer_kwargs={"amp": False, "batch_size": min(128, max(16, len(y) // 8)),
                        "use_swa": False, "early_stopping_patience": 6},
    )
    sota.fit(X.astype(np.float32), y.astype(np.float32), C.astype(np.float32))

    pred_mean, lo, hi = sota.predict(X_te, C_te, return_interval=True)
    cov = float(np.mean((y_te >= lo) & (y_te <= hi)))
    width = float(np.mean(hi - lo))

    # Selection rule
    w = sota.mixture_weights()
    gate_mean = w["gate_mean"]
    sel_freq = w["selection_freq"]
    p = gate_mean.shape[0]

    if select_rule == "none":
        selected = np.zeros(p)  # no claim
    elif select_rule == "mean_only":
        selected = (gate_mean >= 0.4).astype(int)
    elif select_rule == "stability":
        selected = ((gate_mean >= 0.4) & (sel_freq >= 0.5)).astype(int)
    elif select_rule == "bh":
        pv = sota.permutation_pvalues(X_te, y_te, C_te, n_permutations=40)
        selected = pv["rejected"].astype(int)
    elif select_rule == "full":
        stab = (gate_mean >= 0.4) & (sel_freq >= 0.5)
        pv = sota.permutation_pvalues(X_te, y_te, C_te, n_permutations=40)
        selected = (stab | pv["rejected"]).astype(int)
    else:
        raise ValueError(f"unknown select_rule {select_rule!r}")

    psi = sota.mixture_effect_psi(X_te, C_te, delta_quantile=float(delta), n_bootstrap=100)
    sel_metrics = {
        "selection_precision": float("nan"),
        "selection_recall": float("nan"),
        "selection_f1": float("nan"),
        "selection_fdr": float("nan"),
    }
    if true_active is not None:
        sm = selection_metrics(true_active, pred_selected=selected, importance=gate_mean, p=p)
        sel_metrics = {
            "selection_precision": sm["precision"],
            "selection_recall": sm["recall"],
            "selection_f1": sm["f1"],
            "selection_fdr": sm["fdr"],
        }
    return {
        "rmse": rmse(y_te, pred_mean),
        "coverage": cov,
        "interval_width": width,
        "n_selected": int(selected.sum()),
        **sel_metrics,
        "psi_hat": psi["psi_hat"],
        "psi_ci_width": float(psi["ci_high"] - psi["ci_low"]),
    }


def run(seeds, scenarios, delta, out_dir: Path) -> None:
    from deepmix.benchmark.nhanes_like import NhanesLikeConfig, simulate_nhanes_like

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    configs = [
        ("A0_plain_tabpfn", "plain"),
        ("A1_conformal_only", "none"),
        ("A2_gate_mean", "mean_only"),
        ("A3_stability", "stability"),
        ("A4_bh_fdr", "bh"),
        ("A5_full_icl", "full"),
    ]

    for scen_name, scen_cfg in scenarios:
        for seed in seeds:
            data = simulate_nhanes_like(NhanesLikeConfig(seed=seed, **scen_cfg))
            tr, te = data["train"], data["test"]
            X, y, C = tr["X"].astype(np.float32), tr["y"].astype(np.float32), tr["C"].astype(np.float32)
            X_te, y_te, C_te = te["X"].astype(np.float32), te["y"].astype(np.float32), te["C"].astype(np.float32)
            true_active = data.get("truth", {}).get("active_idx")
            p = X.shape[1]
            print(f"\n>>> scenario={scen_name} seed={seed} n={len(y)} p={p}")

            for name, rule in configs:
                try:
                    if rule == "plain":
                        r = run_plain_tabpfn(X, y, C, X_te, y_te, C_te, delta=delta)
                    else:
                        r = run_deepmix_sota(
                            X,
                            y,
                            C,
                            X_te,
                            y_te,
                            C_te,
                            delta=delta,
                            select_rule=rule,
                            true_active=true_active,
                        )
                    r.update({"scenario": scen_name, "seed": seed, "ablation": name})
                    rows.append(r)
                    print(f"  {name:<22} RMSE={r['rmse']:.3f} cov={r['coverage']:.2f} "
                          f"width={r['interval_width']:.2f} n_sel={r['n_selected']} "
                          f"ψ̂={r['psi_hat']:+.3f} ψ_CI_w={r['psi_ci_width']:.3f}")
                except Exception as e:
                    print(f"  {name}: FAIL {type(e).__name__}: {str(e)[:100]}")

    (out_dir / "ablation_results.json").write_text(json.dumps(rows, indent=2))
    (out_dir / "ablation_results.source").write_text(
        "python " + " ".join(shlex.quote(arg) for arg in sys.argv) + "\n"
    )
    # Aggregate
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for k in ("rmse", "coverage", "interval_width", "n_selected",
                  "selection_precision", "selection_recall", "selection_f1",
                  "selection_fdr", "psi_hat", "psi_ci_width"):
            v = r.get(k, float("nan"))
            if isinstance(v, float) and np.isfinite(v):
                agg[r["ablation"]][k].append(v)
            elif isinstance(v, int):
                agg[r["ablation"]][k].append(float(v))

    print(f"\n=== Ablation summary (mean ± std) ===")
    head = f"{'Config':<22} {'RMSE':>12} {'coverage':>12} {'width':>10} {'n_sel':>8} {'ψ̂':>10} {'ψ_CI_w':>10}"
    print(head)
    for name, _ in configs:
        vs = agg.get(name, {})
        def fmt(key):
            arr = vs.get(key, [])
            if not arr:
                return "n/a"
            return f"{np.mean(arr):.3f}±{np.std(arr):.3f}"
        print(f"{name:<22} {fmt('rmse'):>12} {fmt('coverage'):>12} "
              f"{fmt('interval_width'):>10} {fmt('n_selected'):>8} "
              f"{fmt('psi_hat'):>10} {fmt('psi_ci_width'):>10}")

    lines = [
        "# DeepMix-ICL Ablation Study",
        "",
        "Source command:",
        "",
        "```bash",
        "python " + " ".join(shlex.quote(arg) for arg in sys.argv),
        "```",
        "",
        "| Config | RMSE | Coverage | Width | n selected | Selection F1 | FDR | psi | psi CI width |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, _ in configs:
        vs = agg.get(name, {})

        def fmt_md(key):
            arr = vs.get(key, [])
            if not arr:
                return "NA"
            return f"{np.mean(arr):.3f} +/- {np.std(arr):.3f}"

        lines.append(
            f"| {name} | {fmt_md('rmse')} | {fmt_md('coverage')} | "
            f"{fmt_md('interval_width')} | {fmt_md('n_selected')} | "
            f"{fmt_md('selection_f1')} | {fmt_md('selection_fdr')} | "
            f"{fmt_md('psi_hat')} | {fmt_md('psi_ci_width')} |"
        )
    (out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    (out_dir / "SUMMARY.source").write_text(
        "python " + " ".join(shlex.quote(arg) for arg in sys.argv) + "\n"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--out", default="results/ablation")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    scenarios = [
        ("hard", dict(n=1200, p=20, q=4, n_active=6, rho_within=0.60, rho_between=0.20)),
        ("sparse", dict(n=1200, p=25, q=4, n_active=3, rho_within=0.55, rho_between=0.15)),
    ]
    run(seeds, scenarios, args.delta, Path(args.out))


if __name__ == "__main__":
    main()
