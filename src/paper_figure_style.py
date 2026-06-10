"""
Paper-ready matplotlib style for IEEEtran figures.

Usage:
    from paper_figure_style import apply_paper_style, save_paper_figure, PALETTE
    apply_paper_style()
    ...
    save_paper_figure(fig, "reports/figures/my_figure")

Reference: ../../paper_project/paper_state/figure_style_spec.md
"""
from __future__ import annotations

import matplotlib.pyplot as plt

PAPER_RCPARAMS: dict = {
    # --- Output format ---
    "savefig.format": "eps",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "savefig.dpi": 300,
    "savefig.transparent": False,

    # --- Font settings ---
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,

    # --- Line and marker ---
    "lines.linewidth": 1.0,
    "lines.markersize": 4,
    "lines.markeredgewidth": 0.5,

    # --- Axes ---
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.linewidth": 0.3,
    "grid.alpha": 0.4,
    "axes.spines.top": False,
    "axes.spines.right": False,

    # --- Figure size ---
    "figure.figsize": (3.5, 2.5),
    "figure.dpi": 150,

    # --- Legend ---
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "#cccccc",

    # --- Math text ---
    "mathtext.fontset": "stix",
    "mathtext.default": "regular",

    # --- EPS backend ---
    "ps.usedistiller": "none",
    "ps.fonttype": 42,
    "pdf.fonttype": 42,
}

# Figure size templates (inches)
FIG_SINGLE = (3.5, 2.5)
FIG_DOUBLE = (7.0, 3.5)
FIG_SINGLE_TALL = (3.5, 3.5)

# Paper-safe color palette (distinguishable in color and grayscale)
PALETTE: dict[str, str] = {
    "blue":     "#4c78a8",
    "orange":   "#f58518",
    "green":    "#54a24b",
    "red":      "#e45756",
    "purple":   "#b279a2",
    "brown":    "#9d755d",
    "gray":     "#79706e",
    "black":    "#333333",
}


def apply_paper_style() -> None:
    """Apply paper-ready matplotlib rcParams globally."""
    plt.rcParams.update(PAPER_RCPARAMS)


def save_paper_figure(fig: plt.Figure, stem: str, formats: tuple[str, ...] = ("eps", "pdf")) -> None:
    """
    Save figure in paper-ready formats.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    stem : str
        Output path without extension, e.g. "reports/figures/dqi_ablation"
    formats : tuple
        ("eps",) for paper-only; ("eps", "pdf", "png") for full set.
    """
    for fmt in formats:
        path = f"{stem}.{fmt}"
        if fmt == "eps":
            fig.savefig(path, format="eps", dpi=300, bbox_inches="tight",
                        pad_inches=0.02, transparent=False)
        elif fmt == "pdf":
            fig.savefig(path, format="pdf", dpi=300, bbox_inches="tight",
                        pad_inches=0.02)
        elif fmt == "png":
            fig.savefig(path, format="png", dpi=200, bbox_inches="tight",
                        pad_inches=0.02)
        print(f"Saved: {path}")
