"""Stimulus sets for Stage 2 (numerosity), with explicit confound bookkeeping.

The Stage 2 experiments themselves are gated on Stage 1 (see docs/ROADMAP.md).
This module builds and audits the stimuli so that the controls exist before
any numerosity result does.
"""
from __future__ import annotations

import numpy as np

from ..sensory.visual import DotArrayGenerator

FEATURES = ("total_area", "mean_dot_area", "convex_hull_area")


def build_sets(numbers=(1, 2, 3, 4, 5), per_number: int = 40, size: int = 32, seed: int = 0) -> dict:
    """Three stimulus sets (constant_dot, constant_area, random) with features per image."""
    gen = DotArrayGenerator(size=size)
    out = {}
    for k, mode in enumerate(("constant_dot", "constant_area", "random")):
        arrays = gen.dataset(numbers, mode, per_number, seed + 1000 * k)
        out[mode] = {
            "images": np.stack([a.image for a in arrays]),
            "n": np.array([a.n for a in arrays]),
            **{f: np.array([getattr(a, f) for a in arrays]) for f in FEATURES},
        }
    return out


def confound_report(sets: dict) -> dict:
    """Pearson correlation between number and each non-numerical feature, per set."""
    rep = {}
    for mode, d in sets.items():
        rep[mode] = {f: float(np.corrcoef(d["n"], d[f])[0, 1]) for f in FEATURES}
    return rep
