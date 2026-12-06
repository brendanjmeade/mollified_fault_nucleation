"""
Shared minimalist publication plotting style for:
  Meade, B. (2026), "Rupture Nucleation and Slow-Slip Bifurcations on Finite-Width Mollified Faults"

Follows Meade (2026, JGR):
  - Clean white canvas with no background gridlines and no embedded insets
  - Thin crisp axes spines (0.8 pt) with inward ticks on all four sides
  - Concise headers and frame-free legends placed in curve-free regions
"""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def apply_clean_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "axes.linewidth": 0.8,
        "axes.grid": False,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "legend.fontsize": 8.0,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.handletextpad": 0.5,
        "legend.labelspacing": 0.30,
        "figure.dpi": 240,
        "savefig.dpi": 240,
    })


def add_zero_axes(ax, x_zero: bool = True, y_zero: bool = True) -> None:
    if y_zero:
        ax.axhline(0.0, color="0.84", lw=0.7, zorder=0)
    if x_zero:
        ax.axvline(0.0, color="0.84", lw=0.7, zorder=0)


def label_panel(ax, letter: str, title: str = "", x: float = -0.13, y: float = 1.045) -> None:
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=10.2, va="bottom", ha="left")
    if title:
        ax.set_title(title, fontsize=10.0, pad=5.0)


def make_spacetime_cmap() -> LinearSegmentedColormap:
    """Clean diverging cool-white-warm colormap for log(V / V_0) space-time diagrams."""
    stops = [
        (0.00, "#163a66"),
        (0.26, "#4d86bd"),
        (0.50, "#f8f9fa"),
        (0.74, "#e08244"),
        (1.00, "#9e2328"),
    ]
    return LinearSegmentedColormap.from_list("sliprate_div", stops, N=256)
