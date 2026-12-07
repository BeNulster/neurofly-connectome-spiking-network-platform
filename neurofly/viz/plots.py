"""Scientific plots used by experiments and reports (2D visualisation)."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from . import style
from .style import AXIS, BLUE, GRID, INK, INK2, MUTED, plt


def raster(ax, groups: Sequence[tuple[str, np.ndarray, np.ndarray, int]], t0: float = 0.0, t1: Optional[float] = None,
           max_neurons: int = 400, rng: Optional[np.random.Generator] = None, title: str = "",
           min_rows: int = 24):
    """Spike raster for several populations stacked vertically.

    groups: (name, spike_times_ms, neuron_indices, population_size).  Large
    populations are subsampled (uniformly, without replacement) to
    ``max_neurons`` rows so the figure stays legible; the subsample is noted.
    Small populations get at least ``min_rows`` of height and larger ticks.
    """
    rng = rng or np.random.default_rng(0)
    offset = 0.0
    yticks, ylabels = [], []
    for name, t, i, n in groups:
        if n > max_neurons:
            keep = np.sort(rng.choice(n, max_neurons, replace=False))
            remap = -np.ones(n, dtype=int)
            remap[keep] = np.arange(max_neurons)
            m = remap[i] >= 0
            t, i, n_show = t[m], remap[i[m]], max_neurons
            label = f"{name}\n({max_neurons} of {n})"
        else:
            n_show = n
            label = f"{name}\n(n={n})"
        height = max(n_show, min_rows)
        row = height / n_show
        y = offset + (np.asarray(i) + 0.5) * row
        small = n_show < 10
        color = style.POPULATION_COLORS.get(name, BLUE)
        ax.scatter(t, y, s=60 if small else 2.0, marker="|", color=color, linewidths=1.6 if small else 0.8,
                   rasterized=True)
        yticks.append(offset + height / 2)
        ylabels.append(label)
        gap = max(6.0, height / 20)
        offset += height + gap
        ax.axhline(offset - gap / 2, color=GRID, lw=0.8)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.grid(False, axis="y")
    ax.set_xlabel("time (ms)")
    ax.set_xlim(t0, t1 if t1 is not None else ax.get_xlim()[1])
    ax.set_ylim(-2, offset)
    if title:
        ax.set_title(title)


def strip_with_ci(ax, groups: dict[str, np.ndarray], highlight: Optional[str] = None, ylabel: str = "",
                  zero_line: bool = True, title: str = "", rng=None, ci: Optional[dict] = None):
    """Per-replicate values per condition (dots) with mean and 95% bootstrap CI.

    One series: conditions sit at separate x positions; the highlighted
    condition is drawn in the accent colour, the others in muted grey.
    """
    from ..analysis.stats import bootstrap_ci

    rng = rng or np.random.default_rng(0)
    names = list(groups)
    for k, name in enumerate(names):
        v = np.asarray(groups[name], float)
        col = BLUE if (highlight is None or name == highlight) else MUTED
        jitter = rng.uniform(-0.12, 0.12, len(v))
        ax.scatter(np.full(len(v), k) + jitter, v, s=14, color=col, alpha=0.55, linewidths=0, zorder=2)
        lo, hi = ci[name] if ci and name in ci else bootstrap_ci(v)
        ax.plot([k, k], [lo, hi], color=INK, lw=2.0, zorder=3, solid_capstyle="round")
        ax.scatter([k], [v.mean()], s=48, color=col, edgecolors="white", linewidths=2.0, zorder=4)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=0)
    ax.grid(False, axis="x")
    if zero_line:
        ax.axhline(0, color=AXIS, lw=1.0, zorder=1)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)


def mean_ci_lines(ax, x, series: dict[str, np.ndarray], colors: Optional[dict] = None, xlabel: str = "",
                  ylabel: str = "", title: str = "", label_ends: bool = True):
    """Lines of mean +/- 95% bootstrap CI (band) for (replicates x len(x)) arrays."""
    from ..analysis.stats import bootstrap_ci

    colors = colors or {}
    for k, (name, arr) in enumerate(series.items()):
        arr = np.asarray(arr, float)
        col = colors.get(name, style.SLOTS[k % len(style.SLOTS)])
        mean = arr.mean(axis=0)
        cis = np.array([bootstrap_ci(arr[:, j]) for j in range(arr.shape[1])])
        ax.fill_between(x, cis[:, 0], cis[:, 1], color=col, alpha=0.12, linewidth=0)
        ax.plot(x, mean, color=col, label=name)
        ax.scatter(x, mean, s=22, color=col, edgecolors="white", linewidths=1.5, zorder=3)
        if label_ends and len(series) <= 4:
            ax.annotate(name, (x[-1], mean[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK)
    if len(series) >= 2:
        ax.legend(loc="best")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)


def save(fig, path) -> None:
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
