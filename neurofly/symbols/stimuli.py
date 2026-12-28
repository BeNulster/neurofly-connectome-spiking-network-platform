"""Stimulus sets for Stage 3 (symbols): a custom stroke-glyph vocabulary with
affine jitter, split so that test images use jitter never seen in training.

Experiments are gated on Stage 2 (docs/ROADMAP.md).
"""
from __future__ import annotations

import numpy as np

from ..sensory.visual import GLYPHS, render_glyph


def build_glyph_set(per_glyph: int = 30, size: int = 24, seed: int = 0, test_fraction: float = 0.3,
                    max_rotation: float = 15.0, scale_range=(0.8, 1.1), max_shift: float = 0.08) -> dict:
    """Images and labels; the test split draws larger-magnitude jitter than training (out-of-sample)."""
    rng = np.random.default_rng(seed)
    names = sorted(GLYPHS)
    X, y, split = [], [], []
    for label, name in enumerate(names):
        for k in range(per_glyph):
            test = k >= int(per_glyph * (1 - test_fraction))
            lim = 1.0 if test else 0.6
            rot = rng.uniform(-max_rotation, max_rotation) * lim
            sc = rng.uniform(*scale_range)
            sh = rng.uniform(-max_shift, max_shift, 2) * lim
            X.append(render_glyph(name, size=size, rotation_deg=rot, scale=sc, shift=sh))
            y.append(label)
            split.append("test" if test else "train")
    return {"images": np.stack(X), "labels": np.array(y), "split": np.array(split), "names": names}
