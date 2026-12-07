"""2D circuit diagram of the modelled mushroom body, drawn from the connectome."""
from __future__ import annotations

import numpy as np
from matplotlib.patches import FancyArrowPatch

from . import style
from .style import INK, INK2, plt

LAYOUT = {"PN": (0.08, 0.30), "KC": (0.42, 0.30), "APL": (0.42, 0.06), "MBON": (0.80, 0.30), "DAN": (0.80, 0.52)}


def circuit_diagram(mb, path=None, title="Modelled circuit (FlyWire 783, right mushroom body)"):
    """Nodes sized by neuron count, arrows by synapse count (log-scaled); plastic pathway marked."""
    counts = {"PN": mb.pn.n, "KC": mb.kc.n, "APL": 1, "MBON": mb.mbon.n, "DAN": mb.dan.n}
    edges = []
    for name, pr in mb.proj.items():
        edges.append((pr.pre.name, pr.post.name, pr.meta.get("n_synapses_total", pr.n_syn), pr.plastic, pr.n_syn))
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.04, 0.60)
    ax.set_aspect("equal")
    ax.axis("off")
    for pop, (x, y) in LAYOUT.items():
        r = 0.025 + 0.012 * np.log10(counts[pop] + 1)
        ax.add_patch(plt.Circle((x, y), r, color=style.POPULATION_COLORS[pop], alpha=0.9, zorder=3))
        ax.text(x, y, pop, ha="center", va="center", color="white" if pop not in ("MBON", "APL") else INK,
                fontsize=10, fontweight="bold", zorder=4)
        above = pop in ("KC", "DAN")
        ax.text(x, y + r + 0.012 if above else y - r - 0.012, f"{counts[pop]:,} neuron{'s' if counts[pop] > 1 else ''}",
                ha="center", va="bottom" if above else "top", fontsize=8, color=INK2)
    max_syn = max(e[2] for e in edges)
    curv = {("KC", "APL"): -0.35, ("APL", "KC"): -0.35}
    for pre, post, nsyn, plastic, nconn in edges:
        (x0, y0), (x1, y1) = LAYOUT[pre], LAYOUT[post]
        lw = 1.0 + 5.0 * np.log10(nsyn) / np.log10(max_syn)
        inhib = pre == "APL"
        arr = FancyArrowPatch((x0, y0), (x1, y1), connectionstyle=f"arc3,rad={curv.get((pre, post), 0.0)}",
                              arrowstyle="-[" if inhib else "-|>", mutation_scale=14, lw=lw,
                              color=style.RED if inhib else (style.BLUE if plastic else "#8a8a8a"),
                              shrinkA=24, shrinkB=24, zorder=2)
        ax.add_patch(arr)
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        off = {("KC", "APL"): (0.12, 0.0), ("APL", "KC"): (-0.12, 0.0)}.get((pre, post), (0.0, -0.035))
        lab = f"{nsyn:,} synapses" + (" · plastic" if plastic else "")
        ax.text(mx + off[0], my + off[1], lab, ha="center", fontsize=8, color=INK2)
    # dopamine pathway (modulatory)
    ax.add_patch(FancyArrowPatch(LAYOUT["DAN"], ((LAYOUT["KC"][0] + LAYOUT["MBON"][0]) / 2 + 0.03, 0.315),
                                 connectionstyle="arc3,rad=0.25", arrowstyle="-|>", mutation_scale=12, lw=1.5,
                                 color=style.MAGENTA, linestyle=(0, (1, 2.5)), shrinkA=26, shrinkB=4))
    ax.text(0.55, 0.47, "dopamine gates\nKC→MBON plasticity", fontsize=8, color=INK2, ha="center")
    ax.set_title(title, loc="left")
    if path:
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
    return fig
