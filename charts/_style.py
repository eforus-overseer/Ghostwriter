# House style vendored from github.com/eforus-overseer/visual-vocabulary-skill (examples/_style.py, MIT).
"""Shared house style for every example chart in this repository.

All example scripts import from here so the gallery reads as one system:
one validated categorical palette (assigned in fixed slot order, never cycled),
one sequential hue, one diverging pair, recessive axes and gridlines, and
selective direct labels instead of a legend where the chart has a single series.

Usage inside an example script:

    from _style import *            # palette, ink, new_figure, finish
    fig, ax = new_figure()
    ...
    finish(fig, ax, title="...", subtitle="...", out=__file__)
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------
# Palette (light mode).  Categorical slots are ordered for colour-vision-
# deficiency safety on adjacent pairs; use them in order and never cycle.
# ---------------------------------------------------------------------------
CATEGORICAL = [
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 yellow
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 green
    "#4a3aa7",  # 7 violet
    "#e34948",  # 8 red
]
C1, C2, C3, C4, C5, C6, C7, C8 = CATEGORICAL

# Single-hue sequential ramp (blue, light -> dark) for magnitude encodings.
SEQUENTIAL = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
    "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
]

# Diverging pair: cool pole, neutral midpoint, warm pole.
DIVERGING_NEG = "#2a78d6"
DIVERGING_MID = "#f0efec"
DIVERGING_POS = "#e34948"

# Chrome and ink.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
HIGHLIGHT = C2      # the one colour used to single out the point of interest
CONTEXT = "#c3c2b7"  # everything that is not the point of interest

SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("vv_seq", SEQUENTIAL)
DIV_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "vv_div", [DIVERGING_NEG, DIVERGING_MID, DIVERGING_POS]
)

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "text.color": INK,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "ytick.left": False,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "svg.fonttype": "none",   # keep text as text so SVGs stay small and searchable
})

FIGSIZE = (6.4, 4.0)


def new_figure(figsize=FIGSIZE, **kwargs):
    """Create a figure/axes pair with the house style applied."""
    fig, ax = plt.subplots(figsize=figsize, **kwargs)
    return fig, ax


def finish(fig, ax=None, *, title: str, subtitle: str | None = None,
           source: str = "Illustrative data", out: str):
    """Add title/subtitle/source and save next to the calling script as SVG.

    `out` is the calling script's `__file__`; the SVG takes the same stem.
    """
    fig.text(0.02, 0.97, title, fontsize=13, fontweight="bold", color=INK, va="top")
    if subtitle:
        fig.text(0.02, 0.905, subtitle, fontsize=9.5, color=INK_SECONDARY, va="top")
    fig.text(0.02, 0.02, f"Source: {source}", fontsize=8, color=MUTED, va="bottom")
    fig.subplots_adjust(top=0.82, bottom=0.14)
    stem, _ = os.path.splitext(os.path.abspath(out))
    fig.savefig(stem + ".svg", format="svg", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(f"wrote {os.path.relpath(stem + '.svg')}")


def hide_axis(ax):
    """Turn off everything for schematic/diagram charts (maps, flows, networks)."""
    ax.set_axis_off()
    ax.grid(False)


# Allow `from _style import *` to bring in the plotting namespace too.
__all__ = [
    "plt", "matplotlib", "CATEGORICAL", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8",
    "SEQUENTIAL", "SEQ_CMAP", "DIVERGING_NEG", "DIVERGING_MID", "DIVERGING_POS", "DIV_CMAP",
    "SURFACE", "INK", "INK_SECONDARY", "MUTED", "GRID", "BASELINE", "HIGHLIGHT", "CONTEXT",
    "FIGSIZE", "new_figure", "finish", "hide_axis",
]

# Make `_style` importable when a script is run from any working directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
