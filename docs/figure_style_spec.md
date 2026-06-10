# Figure Style Specification — Paper ↔ Experiment Bridge

> **Purpose**: Document the paper's figure style requirements (derived from existing MATLAB-generated EPS figures) and provide the matching matplotlib configuration for Python experiment code.
> **Audience**: Claude Code in the experiment directory. Use the matplotlib rcParams below to produce paper-ready figures.
> **Last updated**: 2026-05-28

---

## 1. Paper Figure Requirements

### 1.1 Format
| Property | Requirement |
|----------|------------|
| Vector format | **EPS** (Encapsulated PostScript) — NOT PNG/JPG |
| Bounding box | 420 × 315 pt (standard IEEEtran figure width) |
| Embedding | All fonts must be embedded (Type 1 or TrueType) |
| Transparency | Not supported in EPS — use opaque colors only |

### 1.2 Reference: Existing MATLAB-Generated Figures

```
Source: MATLAB R2024a, Export to EPS
Format: EPSF-3.0
BoundingBox: 420 × 315 pt
Fonts: Helvetica (MATLAB default)
Line width: ~1.0 pt (MATLAB default)
```

### 1.3 IEEEtran Column Widths

| Layout | Width | Figure file width |
|--------|-------|-------------------|
| Single column | 3.5 in (252 pt) | ~3.5 in |
| Double column (figure*) | 7.0 in (504 pt) | ~7.0 in |

---

## 2. Python matplotlib → Paper EPS Configuration

### 2.1 Recommended rcParams

```python
# paper_figure_style.py — drop this into src/ or configs/
import matplotlib.pyplot as plt

PAPER_RCPARAMS = {
    # --- Output format ---
    "savefig.format": "eps",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "savefig.dpi": 300,          # EPS is vector; dpi only affects raster elements
    "savefig.transparent": False, # IEEE requires white background

    # --- Font settings (match MATLAB/IEEE style) ---
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8,               # IEEEtran caption/axis font size
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,

    # --- Line and marker settings ---
    "lines.linewidth": 1.0,
    "lines.markersize": 4,
    "lines.markeredgewidth": 0.5,

    # --- Axes style ---
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.linewidth": 0.3,
    "grid.alpha": 0.4,
    "axes.spines.top": False,
    "axes.spines.right": False,

    # --- Figure size (single column default) ---
    "figure.figsize": (3.5, 2.5),  # width × height in inches
    "figure.dpi": 150,

    # --- Legend ---
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "#cccccc",

    # --- Math text ---
    "mathtext.fontset": "stix",    # Closest to LaTeX math
    "mathtext.default": "regular",

    # --- PDF/EPS backend ---
    "ps.usedistiller": "none",     # Don't run ghostscript; keep pure EPS
    "ps.fonttype": 42,             # Embed TrueType fonts (not Type 3 bitmap)
    "pdf.fonttype": 42,
}

def apply_paper_style():
    """Apply paper-ready matplotlib style."""
    plt.rcParams.update(PAPER_RCPARAMS)
```

### 2.2 Figure Size Templates

```python
# Single column figure
FIG_SINGLE = (3.5, 2.5)    # width × height (inches)

# Double column figure (figure*)
FIG_DOUBLE = (7.0, 3.5)

# Wide single column (for tall figures)
FIG_SINGLE_TALL = (3.5, 3.5)
```

---

## 3. Figure Save Function (Paper-Ready)

```python
def save_paper_figure(fig, stem: str, formats=("eps", "pdf")):
    """
    Save figure in paper-ready formats.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    stem : str
        Output path without extension (e.g., "reports/figures/dqi_ablation")
    formats : tuple
        ("eps",) for paper; ("eps", "pdf", "png") for full set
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
```

---

## 4. Color Palette (Paper-Safe)

Use these colors for consistency across all figures. They are distinguishable in both color and grayscale print.

```python
PALETTE = {
    "blue":     "#4c78a8",   # Primary (Proposed method)
    "orange":   "#f58518",   # Secondary (Baseline 1)
    "green":    "#54a24b",   # Tertiary (Baseline 2)
    "red":      "#e45756",   # Highlight / warning
    "purple":   "#b279a2",   # Auxiliary
    "brown":    "#9d755d",   # Auxiliary
    "gray":     "#79706e",   # Neutral
    "black":    "#333333",   # Text / reference lines
}
```

### Color Assignment Convention

| Method Category | Color |
|-----------------|-------|
| Proposed (Full DQI, ESN-DDQN) | `blue` `#4c78a8` |
| Ablation / Variant | `orange` `#f58518` |
| Baseline (fixed overlay, fixed underlay) | `green` `#54a24b` |
| No-DQI / Random | `gray` `#79706e` |

---

## 5. Figure Quality Checklist

Before considering a figure "paper-ready", verify:

- [ ] Saved as `.eps` (not just `.png`)
- [ ] Fonts are embedded (`pdffonts file.pdf` or open EPS in text editor, search for `FontName`)
- [ ] Axis labels use paper notation (e.g., `$\\Phi_t^{\\prime j}$` not `dqi_value`)
- [ ] No title on figure (captions go in LaTeX `\caption{}`)
- [ ] Legend is inside the plot area, no overlapping data
- [ ] Line widths ≥ 0.8 pt (too thin = invisible in print)
- [ ] Colors are distinguishable in grayscale (test: `fig.savefig('test_gray.pdf'); os.system('convert test_gray.pdf -colorspace gray test_gray.png')`)
- [ ] All text elements ≥ 7 pt (smaller = illegible in print)
- [ ] Grid lines are light gray, not black

---

## 6. Common Figure Types & Templates

### 6.1 DQI Scatter (Predicted vs. Measured)

```python
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharex=True, sharey=True)
for ax, (label, color) in zip(axes, [("Weighted", PALETTE["gray"]),
                                      ("Ridge", PALETTE["orange"]),
                                      ("Transformer", PALETTE["blue"])]):
    ax.scatter(y_true, y_pred, s=3, alpha=0.3, color=color, edgecolors="none")
    ax.plot([0, 1], [0, 1], color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Measured packet success $1 - \\mathrm{PER}_t^j$")
    ax.set_ylabel("Predicted DQI $\\Phi_t^{\\prime j}$")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title(label, fontsize=9)
    ax.set_aspect("equal")
```

### 6.2 Ablation Bar Chart

```python
fig, ax = plt.subplots(figsize=(3.5, 2.5))
bars = ax.bar(labels, values, color=[PALETTE["blue"], PALETTE["orange"],
                                      PALETTE["green"], PALETTE["gray"]])
ax.set_ylabel("MAE")
ax.tick_params(axis="x", rotation=25)
```

### 6.3 Convergence / Learning Curve

```python
fig, ax = plt.subplots(figsize=(3.5, 2.5))
ax.plot(episodes, reward, linewidth=1.0, color=PALETTE["blue"], label="ESN-DDQN")
ax.plot(episodes, baseline, linewidth=1.0, color=PALETTE["gray"],
        linestyle="--", label="DQN")
ax.set_xlabel("Episode")
ax.set_ylabel("Average reward")
ax.legend()
```

---

## 7. LaTeX Integration

In `main.tex`, figures are included as:

```latex
\begin{figure}[t]
    \centering
    \includegraphics[width=\columnwidth]{FigX.pdf}  % or .eps
    \caption{...}
    \label{figX}
\end{figure}
```

The paper uses `\graphicspath{{figures/pdf/}}` — PDF format is the primary, EPS is the fallback. For new experiment figures, output BOTH PDF and EPS.

---

## References

- `figures/eps/Fig4.eps` — reference MATLAB-generated figure style
- IEEEtran.cls — figure formatting constraints
- matplotlib rcParams docs: https://matplotlib.org/stable/users/explain/customizing.html
