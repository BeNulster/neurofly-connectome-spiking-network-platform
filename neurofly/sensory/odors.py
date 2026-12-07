"""Synthetic odor stimuli expressed as projection-neuron (PN) activation patterns.

These stimuli are *artificial*: an odor is a vector of activations in [0, 1],
one per PN type (glomerular channel).  All PNs of one type receive the same
rate, reflecting the strong correlation of sister PNs.  Real odor response
profiles (e.g. the DoOR database) could replace this generator later.
"""
from __future__ import annotations

import numpy as np

__all__ = ["OdorSpace", "cosine_similarity"]


def cosine_similarity(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


class OdorSpace:
    """Generator of random odors and odor morphs over ``n_channels`` PN types.

    Parameters
    ----------
    n_channels : number of PN types (glomeruli).
    p_active : probability that a channel responds to a random odor.
    low, high : responding channels draw activation uniformly in [low, high].
    """

    def __init__(self, n_channels: int, p_active: float = 0.3, low: float = 0.3, high: float = 1.0):
        self.n = int(n_channels)
        self.p_active, self.low, self.high = float(p_active), float(low), float(high)

    def random(self, rng: np.random.Generator, n_odors: int | None = None) -> np.ndarray:
        shape = (self.n,) if n_odors is None else (n_odors, self.n)
        active = rng.random(shape) < self.p_active
        return np.where(active, rng.uniform(self.low, self.high, shape), 0.0)

    @staticmethod
    def morph(a, b, alpha: float) -> np.ndarray:
        """Linear mixture (1 - alpha) a + alpha b (alpha = 0 -> a, 1 -> b)."""
        return (1.0 - alpha) * np.asarray(a, float) + alpha * np.asarray(b, float)

    def similar_pair(self, rng, similarity_target: float, tol: float = 0.02, max_tries: int = 10000):
        """Two odors with cosine similarity close to the target (built by morphing)."""
        a, b = self.random(rng), self.random(rng)
        lo, hi = 0.0, 1.0
        # bisection on the mixing weight of a into b: b' = morph(b, a, w)
        for _ in range(60):
            w = 0.5 * (lo + hi)
            c = cosine_similarity(a, self.morph(b, a, w))
            if abs(c - similarity_target) < tol:
                break
            if c < similarity_target:
                lo = w
            else:
                hi = w
        return a, self.morph(b, a, w)
