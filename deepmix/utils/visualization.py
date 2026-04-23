"""
Visualization utilities for DeepMix analysis outputs.

All functions return matplotlib Figure objects for flexible display/saving.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import matplotlib.pyplot as plt  # noqa: F401
    import matplotlib.gridspec as gridspec  # noqa: F401
    import seaborn as sns  # noqa: F401
    _HAS_PLOT = True
except ImportError:
    _HAS_PLOT = False


def _require_plot() -> None:
    if not _HAS_PLOT:
        raise ImportError("matplotlib and seaborn are required for visualization. "
                          "Install with: pip install matplotlib seaborn")


def plot_mixture_weights(
    weights_dict: dict[str, Any],
    title: str = "Mixture Weights (Gate Values)",
    ci_lower: np.ndarray | None = None,
    ci_upper: np.ndarray | None = None,
    figsize: tuple = (8, 5),
) -> "plt.Figure":
    """
    Horizontal bar plot of mixture weights ranked by magnitude.

    Parameters
    ----------
    weights_dict : output of get_mixture_weights() or bootstrap_mixture_weights()
    title        : plot title
    ci_lower     : (p,) lower CI bound (optional)
    ci_upper     : (p,) upper CI bound (optional)
    figsize      : figure size

    Returns
    -------
    matplotlib Figure
    """
    _require_plot()

    weights = weights_dict.get("weights_mean", weights_dict.get("weights"))
    gates = weights_dict.get("gates_mean", weights_dict.get("gates"))
    names = weights_dict["names"]
    selected = weights_dict.get("selected", (gates >= 0.5).astype(float))

    order = np.argsort(weights)[::-1]
    w_sorted = weights[order]
    names_sorted = [names[i] for i in order]
    sel_sorted = selected[order]

    colors = ["#e74c3c" if s >= 0.5 else "#95a5a6" for s in sel_sorted]

    fig, ax = plt.subplots(figsize=figsize)
    y_pos = np.arange(len(names_sorted))

    if ci_lower is not None and ci_upper is not None:
        xerr_lo = (w_sorted - ci_lower[order]).clip(0)
        xerr_hi = (ci_upper[order] - w_sorted).clip(0)
        ax.barh(y_pos, w_sorted, color=colors, xerr=[xerr_lo, xerr_hi],
                capsize=4, error_kw={"elinewidth": 1.5})
    else:
        ax.barh(y_pos, w_sorted, color=colors)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names_sorted, fontsize=10)
    ax.set_xlabel("Normalized Weight (w_j = g_j / Σg_j)")
    ax.set_title(title)
    ax.axvline(0, color="black", linewidth=0.5)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#e74c3c", label="Selected (gate ≥ 0.5)"),
        Patch(facecolor="#95a5a6", label="Not selected"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    plt.tight_layout()
    return fig


def plot_dose_response(
    dr_dict: dict[str, Any],
    exposure_name: str = "Exposure",
    outcome_name: str = "Predicted Y",
    figsize: tuple = (7, 4),
) -> "plt.Figure":
    """
    Line plot of single-exposure dose-response curve.

    Parameters
    ----------
    dr_dict       : output of dose_response_single()
    exposure_name : label for x-axis
    outcome_name  : label for y-axis
    figsize       : figure size

    Returns
    -------
    matplotlib Figure
    """
    _require_plot()

    x = dr_dict["exposure_values"]
    y = dr_dict["y_pred"]
    ci_lo = dr_dict.get("ci_lower")
    ci_hi = dr_dict.get("ci_upper")

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(x, y, color="#2980b9", linewidth=2, label="Predicted Y")

    if ci_lo is not None and ci_hi is not None:
        ax.fill_between(x, ci_lo, ci_hi, alpha=0.25, color="#2980b9", label="95% CI")

    ax.set_xlabel(exposure_name)
    ax.set_ylabel(outcome_name)
    ax.set_title(f"Dose-Response: {exposure_name}")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_interaction_surface(
    surf_dict: dict[str, Any],
    name_i: str = "Exposure i",
    name_j: str = "Exposure j",
    outcome_name: str = "Predicted Y",
    figsize: tuple = (7, 5),
    kind: str = "contour",
) -> "plt.Figure":
    """
    Contour or 3D surface plot of bivariate interaction.

    Parameters
    ----------
    surf_dict    : output of interaction_surface()
    name_i, name_j : axis labels
    outcome_name  : colorbar label
    figsize       : figure size
    kind          : "contour" or "3d"

    Returns
    -------
    matplotlib Figure
    """
    _require_plot()

    gi = surf_dict["grid_i"]
    gj = surf_dict["grid_j"]
    Z = surf_dict["y_matrix"]
    GI, GJ = np.meshgrid(gi, gj, indexing="ij")

    if kind == "3d":
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(GI, GJ, Z, cmap="viridis", alpha=0.85)
        ax.set_xlabel(name_i)
        ax.set_ylabel(name_j)
        ax.set_zlabel(outcome_name)
        ax.set_title(f"Interaction Surface: {name_i} × {name_j}")
    else:
        fig, ax = plt.subplots(figsize=figsize)
        cp = ax.contourf(GI, GJ, Z, levels=20, cmap="viridis")
        plt.colorbar(cp, ax=ax, label=outcome_name)
        ax.contour(GI, GJ, Z, levels=10, colors="white", alpha=0.4, linewidths=0.5)
        ax.set_xlabel(name_i)
        ax.set_ylabel(name_j)
        ax.set_title(f"Interaction Surface: {name_i} × {name_j}")

    plt.tight_layout()
    return fig


def plot_overall_effect(
    oe_dict: dict[str, Any],
    figsize: tuple = (7, 4),
) -> "plt.Figure":
    """
    Plot overall mixture effect across quantile comparisons.

    Parameters
    ----------
    oe_dict : output of overall_mixture_effect()
    figsize : figure size

    Returns
    -------
    matplotlib Figure
    """
    _require_plot()

    q_grid = oe_dict["q_high_grid"]
    delta = oe_dict["delta_y"]
    ci_lo = oe_dict.get("ci_lower")
    ci_hi = oe_dict.get("ci_upper")
    q_low = oe_dict["q_low"]

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(q_grid, delta, "o-", color="#27ae60", linewidth=2, markersize=5,
            label="ΔY (high vs reference)")

    if ci_lo is not None and ci_hi is not None:
        ax.fill_between(q_grid, ci_lo, ci_hi, alpha=0.25, color="#27ae60", label="95% CI")

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel(f"Comparison quantile (q_high), reference = {q_low:.2f}")
    ax.set_ylabel("ΔY = Y(q_high) − Y(q_low)")
    ax.set_title("Overall Mixture Effect")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_training_history(
    history: dict[str, list[float]],
    figsize: tuple = (12, 8),
) -> "plt.Figure":
    """
    Multi-panel training history plot.

    Parameters
    ----------
    history : dict from DeepMixTrainer.history
    figsize : figure size

    Returns
    -------
    matplotlib Figure
    """
    _require_plot()

    fig, axes = plt.subplots(2, 2, figsize=figsize)

    epochs = range(len(history["train_total"]))

    # Panel 1: Total loss
    axes[0, 0].plot(epochs, history["train_total"], label="Train Total", color="#2980b9")
    axes[0, 0].set_title("Total Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Panel 2: Prediction vs validation
    axes[0, 1].plot(epochs, history["train_pred"], label="Train Pred", color="#e74c3c")
    axes[0, 1].plot(epochs, history["val_pred"], label="Val Pred", color="#c0392b",
                    linestyle="--", alpha=0.7)
    axes[0, 1].set_title("Prediction Loss")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Panel 3: Reconstruction + sparsity
    axes[1, 0].plot(epochs, history["train_recon"], label="Reconstruction", color="#27ae60")
    ax2 = axes[1, 0].twinx()
    ax2.plot(epochs, history["train_sparsity"], label="Sparsity", color="#8e44ad",
             linestyle="--", alpha=0.7)
    axes[1, 0].set_title("Reconstruction & Sparsity Losses")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].legend(loc="upper left")
    ax2.legend(loc="upper right")
    axes[1, 0].grid(True, alpha=0.3)

    # Panel 4: Active gates
    phases = history.get("phase", [])
    colors_phase = {1: "#3498db", 2: "#f39c12", 3: "#27ae60"}
    c_list = [colors_phase.get(ph, "#95a5a6") for ph in phases] if phases else "#95a5a6"
    axes[1, 1].scatter(epochs, history["n_active_gates"], c=c_list, s=8, alpha=0.7)
    axes[1, 1].set_title("Active Gates (threshold=0.5)")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("# Selected Features")
    axes[1, 1].grid(True, alpha=0.3)

    if phases:
        from matplotlib.patches import Patch
        legend_els = [Patch(facecolor=v, label=f"Phase {k}") for k, v in colors_phase.items()]
        axes[1, 1].legend(handles=legend_els, fontsize=8)

    plt.suptitle("DeepMix Training History", fontsize=13, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_gate_distribution(
    gates: np.ndarray,
    names: list[str] | None = None,
    threshold: float = 0.5,
    figsize: tuple = (8, 4),
) -> "plt.Figure":
    """
    Histogram + rug plot of gate values showing the sparsity distribution.

    Parameters
    ----------
    gates     : (p,) array of gate values
    names     : list of exposure names (optional)
    threshold : gate selection threshold
    figsize   : figure size

    Returns
    -------
    matplotlib Figure
    """
    _require_plot()

    p = len(gates)
    if names is None:
        names = [f"X{i+1}" for i in range(p)]

    fig, ax = plt.subplots(figsize=figsize)
    colors = ["#e74c3c" if g >= threshold else "#95a5a6" for g in gates]
    x_pos = np.arange(p)

    ax.bar(x_pos, gates, color=colors, edgecolor="white", linewidth=0.5)
    ax.axhline(threshold, color="black", linewidth=1.5, linestyle="--",
               label=f"Threshold = {threshold}")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Gate Value")
    ax.set_title("Feature Gate Values (Hard-Concrete)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    n_sel = int((gates >= threshold).sum())
    ax.text(0.98, 0.95, f"Selected: {n_sel}/{p}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))

    plt.tight_layout()
    return fig
