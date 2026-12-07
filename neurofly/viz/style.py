"""Shared figure style.

Colour roles follow a validated categorical palette (fixed slot order, never
cycled; checked for colour-vision-deficiency separation), hairline solid
grids, 2 px lines, legends for every multi-series chart, and text in neutral
inks rather than series colours.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = SLOTS
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
MUTED = "#9c9c9c"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = ("#257de0", "#efefef", "#ec4647")

# Population colours are fixed by identity (never by rank) across every figure.
POPULATION_COLORS = {"PN": BLUE, "KC": ORANGE, "APL": AQUA, "MBON": YELLOW, "DAN": MAGENTA, "VPN": GREEN,
                     "DPM": VIOLET}


def apply() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=SLOTS),
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "lines.markersize": 6,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "legend.labelcolor": INK,
        "text.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 110,
    })


def subtitle(ax, text: str) -> None:
    """Secondary-ink line between an axes title and the plot (re-pads the title)."""
    ax.set_title(ax.get_title(loc="left"), pad=16, loc="left")
    ax.text(0.0, 1.012, text, transform=ax.transAxes, fontsize=8, color=INK2, va="bottom", ha="left")


apply()
