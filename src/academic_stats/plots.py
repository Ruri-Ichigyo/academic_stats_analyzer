"""Optional matplotlib figures for experiment reports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_length_sensitivity(df: pd.DataFrame, path: str | Path) -> Path | None:
    """Horizontal bars of the strongest feature-length Spearman correlations."""

    if df is None or df.empty or not {"feature", "spearman_rho"}.issubset(df.columns):
        return None
    top = df.dropna(subset=["spearman_rho"]).head(20).iloc[::-1]
    if top.empty:
        return None

    plt = _pyplot()
    colors = {
        "high": "#b94a48",
        "moderate": "#d99a5b",
        "low": "#6b8e6b",
        "unknown": "#999999",
    }
    fig, axis = plt.subplots(figsize=(8.5, max(3.0, 0.32 * len(top))))
    bar_colors = [
        colors.get(str(label), "#999999")
        for label in top.get("length_sensitivity", ["unknown"] * len(top))
    ]
    axis.barh(top["feature"], top["spearman_rho"], color=bar_colors)
    axis.axvline(0.0, color="#333333", linewidth=0.8)
    for threshold in (-0.5, 0.5):
        axis.axvline(threshold, color="#777777", linewidth=0.6, linestyle="--")
    axis.set_xlabel("Spearman rho with word_count")
    axis.set_title("Length sensitivity (E4)")
    axis.set_xlim(-1.05, 1.05)
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_correlation_heatmap(
    correlation: pd.DataFrame,
    path: str | Path,
) -> Path | None:
    """Spearman correlation heatmap over all available features."""

    if correlation is None or correlation.empty:
        return None
    matrix = correlation.to_numpy(dtype=float)
    if matrix.size == 0:
        return None

    plt = _pyplot()
    size = max(6.0, min(14.0, 0.18 * len(correlation) + 3))
    fig, axis = plt.subplots(figsize=(size, size))
    image = axis.imshow(
        np.ma.masked_invalid(matrix),
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        interpolation="nearest",
    )
    labels = list(correlation.columns)
    axis.set_xticks(range(len(labels)))
    axis.set_yticks(range(len(labels)))
    axis.set_xticklabels(labels, rotation=90, fontsize=5)
    axis.set_yticklabels(labels, fontsize=5)
    axis.set_title("Feature redundancy (Spearman, E5)", fontsize=10)
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path
