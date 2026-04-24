"""
Publication-ready report for DeepMix-based environmental mixture analyses.

Produces the figure set expected by BKMR/qgcomp workflows:

* PIP bar (Posterior Inclusion Probability analogue: stability-selection frequency)
* Dose-response matrix for top-K exposures
* Bivariate interaction heatmap for top pairs
* Exposure network (correlation + importance)
* LaTeX summary table

Callable directly or via :func:`deepmix.api.DeepMixSOTA.publication_report`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_PLOT = True
except ImportError:  # pragma: no cover
    _HAS_PLOT = False


# ---------------------------------------------------------------------------
# Individual plots
# ---------------------------------------------------------------------------


def plot_pip_bar(
    weights: dict,
    names: list[str] | None = None,
    out_path: str | Path | None = None,
    title: str = "Stability-selection frequency (PIP analogue)",
    threshold: float = 0.5,
) -> None:
    """Horizontal bar chart of selection frequency per exposure (sorted)."""
    if not _HAS_PLOT:
        return
    freq = np.asarray(weights["selection_freq"])
    mean = np.asarray(weights["gate_mean"])
    p = len(freq)
    if names is None:
        names = [f"X{i+1:02d}" for i in range(p)]

    order = np.argsort(-freq)
    freq_s, mean_s = freq[order], mean[order]
    names_s = [names[i] for i in order]

    fig, ax = plt.subplots(figsize=(6, max(3, 0.3 * p)))
    colors = ["#2c7fb8" if f >= threshold else "#bdbdbd" for f in freq_s]
    y_pos = np.arange(p)
    ax.barh(y_pos, freq_s, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names_s, fontsize=9)
    ax.invert_yaxis()
    ax.axvline(threshold, color="red", linestyle=":", linewidth=1)
    ax.set_xlabel("Selection frequency across ensemble")
    ax.set_xlim(0, 1.05)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="x", alpha=0.3)

    # Annotate selection
    for i, (f, m) in enumerate(zip(freq_s, mean_s)):
        if f >= threshold:
            ax.text(f + 0.02, i, f"μ={m:.2f}", fontsize=8, va="center")

    plt.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_dose_response_matrix(
    model: Any,
    X: np.ndarray,
    weights: dict,
    names: list[str] | None = None,
    top_k: int = 5,
    C: np.ndarray | None = None,
    out_path: str | Path | None = None,
    device: str = "cpu",
    grid_points: int = 50,
) -> None:
    """Plot dose-response curves for top-k selected exposures."""
    if not _HAS_PLOT:
        return
    from ..analysis.dose_response import dose_response_single

    p = len(weights["gate_mean"])
    if names is None:
        names = [f"X{i+1:02d}" for i in range(p)]

    importance = np.asarray(weights["importance"])
    top_idx = np.argsort(-importance)[:top_k].tolist()

    ncols = min(top_k, 3)
    nrows = int(np.ceil(top_k / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")

    for i, idx in enumerate(top_idx):
        ax = axes.ravel()[i]
        ax.axis("on")
        try:
            dr = dose_response_single(model, X, idx, C=C, grid_points=grid_points, device=device)
            ax.plot(dr["exposure_values"], dr["y_pred"], color="#2c7fb8", linewidth=2)
            if dr.get("ci_lower") is not None:
                ax.fill_between(
                    dr["exposure_values"], dr["ci_lower"], dr["ci_upper"],
                    alpha=0.2, color="#2c7fb8",
                )
            ax.set_title(f"{names[idx]}  (importance={importance[idx]:.3f})", fontsize=10)
            ax.set_xlabel(names[idx])
            ax.set_ylabel(r"$\widehat{Y}$")
            ax.grid(alpha=0.3)
        except Exception as e:
            ax.text(0.5, 0.5, f"{type(e).__name__}", ha="center", va="center")

    fig.suptitle("Dose-response curves (top features by importance)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_interaction_heatmap(
    model: Any,
    X: np.ndarray,
    weights: dict,
    names: list[str] | None = None,
    top_pairs: int = 3,
    C: np.ndarray | None = None,
    out_path: str | Path | None = None,
    device: str = "cpu",
    grid_size: int = 30,
) -> None:
    """Plot bivariate interaction surfaces for top-pair exposures."""
    if not _HAS_PLOT:
        return
    from ..analysis.dose_response import interaction_surface

    p = len(weights["gate_mean"])
    if names is None:
        names = [f"X{i+1:02d}" for i in range(p)]

    importance = np.asarray(weights["importance"])
    top_idx = np.argsort(-importance)[: min(5, top_pairs + 2)].tolist()
    pairs = [(i, j) for k, i in enumerate(top_idx) for j in top_idx[k + 1:]][:top_pairs]
    if not pairs:
        return

    ncols = min(len(pairs), 3)
    nrows = int(np.ceil(len(pairs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")

    for k, (i, j) in enumerate(pairs):
        ax = axes.ravel()[k]
        ax.axis("on")
        try:
            surf = interaction_surface(model, X, i, j, C=C, grid_size=grid_size, device=device)
            im = ax.imshow(
                surf["y_matrix"],
                origin="lower",
                extent=(surf["grid_j"][0], surf["grid_j"][-1], surf["grid_i"][0], surf["grid_i"][-1]),
                aspect="auto",
                cmap="RdBu_r",
            )
            ax.set_xlabel(names[j])
            ax.set_ylabel(names[i])
            ax.set_title(f"{names[i]} × {names[j]}", fontsize=10)
            plt.colorbar(im, ax=ax, fraction=0.045)
        except Exception as e:
            ax.text(0.5, 0.5, f"{type(e).__name__}", ha="center", va="center")

    fig.suptitle("Bivariate interaction surfaces", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_exposure_network(
    weights: dict,
    correlation: np.ndarray,
    names: list[str] | None = None,
    threshold: float = 0.3,
    out_path: str | Path | None = None,
    title: str = "Exposure network (|corr| ≥ threshold)",
) -> None:
    """Draw exposure correlation network with node size = importance."""
    if not _HAS_PLOT:
        return

    p = correlation.shape[0]
    if names is None:
        names = [f"X{i+1:02d}" for i in range(p)]
    importance = np.asarray(weights["importance"])
    imp_norm = importance / (importance.max() + 1e-12)

    # Circular layout
    theta = np.linspace(0, 2 * np.pi, p, endpoint=False)
    xs, ys = np.cos(theta), np.sin(theta)

    fig, ax = plt.subplots(figsize=(7, 7))

    # Edges
    for i in range(p):
        for j in range(i + 1, p):
            c = correlation[i, j]
            if abs(c) >= threshold:
                color = "#d62728" if c > 0 else "#1f77b4"
                ax.plot([xs[i], xs[j]], [ys[i], ys[j]],
                        color=color, alpha=min(1.0, abs(c)), linewidth=abs(c) * 2)

    # Nodes
    for i in range(p):
        size = 80 + 500 * imp_norm[i]
        ax.scatter(xs[i], ys[i], s=size, color="#ffbf00", edgecolor="black", zorder=3)
        ax.text(xs[i] * 1.12, ys[i] * 1.12, names[i],
                fontsize=9, ha="center", va="center")

    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11)

    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
# LaTeX table
# ---------------------------------------------------------------------------


def write_latex_table(
    report: dict,
    names: list[str],
    out_path: str | Path,
    caption: str = "DeepMix mixture-weight summary",
) -> None:
    """Write a LaTeX-formatted summary table of weights + p-values + CIs."""
    weights = report["weights"]
    pvals = report.get("pvalues", {})
    has_pv = bool(pvals) and "pvalue_bh" in pvals

    rows = []
    for i, nm in enumerate(names):
        row = {
            "exposure": nm,
            "gate_mean": float(weights["gate_mean"][i]),
            "selection_freq": float(weights["selection_freq"][i]),
            "ci_lower": float(weights["ci_lower"][i]),
            "ci_upper": float(weights["ci_upper"][i]),
            "importance": float(weights["importance"][i]),
            "selected": int(weights["selected"][i]),
        }
        if has_pv:
            row["pvalue"] = float(pvals["pvalue"][i])
            row["pvalue_bh"] = float(pvals["pvalue_bh"][i])
            row["rejected"] = bool(pvals["rejected"][i])
        rows.append(row)

    # Sort by importance (descending)
    rows = sorted(rows, key=lambda r: -r["importance"])

    lines: list[str] = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    if has_pv:
        header = (
            r"\begin{tabular}{lrrrrcc}"
            "\n" + r"\hline"
            + "\n" + r"Exposure & Gate $\mu$ & Freq. & 95\% CI & $p$ (BH) & Selected \\"
            + "\n" + r"\hline"
        )
    else:
        header = (
            r"\begin{tabular}{lrrrc}"
            "\n" + r"\hline"
            + "\n" + r"Exposure & Gate $\mu$ & Freq. & 95\% CI & Selected \\"
            + "\n" + r"\hline"
        )
    lines.append(header)
    for r in rows:
        ci = f"[{r['ci_lower']:.2f}, {r['ci_upper']:.2f}]"
        sel = r"\checkmark" if r["selected"] else "-"
        if has_pv:
            pv = r["pvalue_bh"]
            pvs = f"{pv:.3g}" + (r"*" if r.get("rejected", False) else "")
            lines.append(
                f"{r['exposure']} & {r['gate_mean']:.3f} & {r['selection_freq']:.2f} & "
                f"{ci} & {pvs} & {sel} \\\\"
            )
        else:
            lines.append(
                f"{r['exposure']} & {r['gate_mean']:.3f} & {r['selection_freq']:.2f} & "
                f"{ci} & {sel} \\\\"
            )
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(r"\end{table}")

    Path(out_path).write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# One-stop orchestration
# ---------------------------------------------------------------------------


def publication_report(
    sota,
    X: np.ndarray,
    Y: np.ndarray | None = None,
    C: np.ndarray | None = None,
    names: list[str] | None = None,
    outdir: str | Path = "./deepmix_report",
    top_k: int = 5,
    top_pairs: int = 3,
    n_permutations: int = 200,
) -> dict:
    """
    Produce the full BKMR-style figure set for a fitted DeepMixSOTA instance.

    Parameters
    ----------
    sota : DeepMixSOTA (fitted)
    X : (n, p) feature matrix (typically a calibration/held-out set)
    Y : (n,) target; if provided, enables permutation p-values and coverage
    C : (n, q) covariates
    names : exposure names
    outdir : output directory
    top_k : number of top exposures for dose-response panel
    top_pairs : number of top pairs for interaction heatmap
    n_permutations : permutation test iterations
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not sota._fitted:
        raise RuntimeError("DeepMixSOTA must be fit() before publication_report")

    # Full report from DeepMixSOTA (weights + pvalues + coverage)
    rep = sota.report(X, Y, C, n_permutations=n_permutations) if Y is not None else {"weights": sota.mixture_weights()}
    weights = rep["weights"]
    p = len(weights["gate_mean"])
    if names is None:
        names = [f"X{i+1:02d}" for i in range(p)]

    # Use the first ensemble member as the "representative" predictor for
    # dose-response and interaction plots.
    model = sota.members[0]

    plot_pip_bar(weights, names, out_path=outdir / "pip_bar.png")
    plot_dose_response_matrix(
        model, X, weights, names=names, top_k=top_k, C=C,
        out_path=outdir / "dose_response.png", device=sota.device,
    )
    plot_interaction_heatmap(
        model, X, weights, names=names, top_pairs=top_pairs, C=C,
        out_path=outdir / "interactions.png", device=sota.device,
    )

    # Researcher-facing cards: component evidence + prioritized combinations.
    from ..analysis.mixture_insights import (
        mixture_insight_cards,
        pairwise_synergy_screen,
        write_insight_cards_markdown,
    )

    importance = np.asarray(weights.get("importance", weights["gate_mean"]))
    candidate_count = min(p, max(2, top_k, top_pairs + 2))
    candidate_indices = np.argsort(-importance)[:candidate_count].tolist()
    interaction_screen = {"pairs": [], "score_type": "friedman_h2", "grid_size": 8}
    if top_pairs > 0 and len(candidate_indices) >= 2:
        try:
            def _surface_predict(Xq, Cq):
                if getattr(sota, "backend", None) == "tabpfn_hybrid" and getattr(sota, "_tabpfn_members", []):
                    return sota._tabpfn_predict(Xq, Cq)[0]
                from ..training.trainer import ensemble_predict
                return ensemble_predict(sota.members, Xq, Cq, return_std=False, device=sota.device)

            interaction_screen = pairwise_synergy_screen(
                _surface_predict,
                X,
                C,
                candidate_indices=candidate_indices,
                names=names,
                grid_size=8,
                max_pairs=top_pairs,
            )
        except Exception as e:
            interaction_screen = {
                "pairs": [],
                "score_type": "friedman_h2",
                "grid_size": 8,
                "error": f"{type(e).__name__}: {e}",
            }

    insights = mixture_insight_cards(
        weights,
        pvalues=rep.get("pvalues"),
        interaction_screen=interaction_screen,
        names=names,
        top_k=top_k,
        top_pairs=top_pairs,
    )
    rep["insight_cards"] = insights
    write_insight_cards_markdown(insights, outdir / "insight_cards.md")

    # Exposure network using empirical correlation of X
    try:
        corr = np.corrcoef(X.T)
        plot_exposure_network(weights, corr, names=names, out_path=outdir / "exposure_network.png")
    except Exception:
        pass

    # LaTeX table
    write_latex_table(rep, names, out_path=outdir / "summary_table.tex")

    # JSON dump of raw values
    import json

    def _to_list(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.floating, np.integer)):
            return float(v)
        if isinstance(v, dict):
            return {k: _to_list(vv) for k, vv in v.items()}
        if isinstance(v, (list, tuple)):
            return [_to_list(x) for x in v]
        return v

    with (outdir / "report.json").open("w") as f:
        json.dump(_to_list(rep), f, indent=2, default=str)
    with (outdir / "insight_cards.json").open("w") as f:
        json.dump(_to_list(insights), f, indent=2, default=str)

    return {"report": rep, "outdir": str(outdir)}
