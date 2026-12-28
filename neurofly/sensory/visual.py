"""Visual stimuli and an artificial early-visual front end (for Stages 2-3).

Everything here is *artificial*: synthetic images and a centre-surround
filter bank standing in for the fly's optic lobes.  The connectome pathway
from visual projection neurons (VPNs) into the mushroom body is real
(FlyWire); the mapping from images to VPN rates is not, and is labelled as
such wherever it is used.

Numerosity stimuli follow standard practice in numerical-cognition research:
numerical and non-numerical magnitudes (total dot area, dot size, convex hull,
density) covary in natural stimuli, so stimulus sets must decorrelate them
(e.g. Gebuis & Reynvoet 2011, Behav Res Methods 43:981) or a learner can
"count" by reading total luminance.  Every generated image therefore carries
its non-numerical features so that confound regressions and control sets
can be built.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["DotArray", "DotArrayGenerator", "GLYPHS", "render_glyph", "DoGRetina", "RandomFeatureEncoder"]


@dataclass
class DotArray:
    image: np.ndarray            # (H, W) float in [0, 1]
    n: int
    radii: np.ndarray
    centres: np.ndarray
    total_area: float            # pixels
    mean_dot_area: float
    convex_hull_area: float
    mode: str


def _hull_area(points: np.ndarray) -> float:
    if len(points) < 3:
        return 0.0
    from scipy.spatial import ConvexHull
    try:
        return float(ConvexHull(points).volume)
    except Exception:  # collinear points
        return 0.0


class DotArrayGenerator:
    """Images of 1..max_n non-overlapping dots on a dark background.

    modes
    -----
    ``constant_dot``   every dot has radius ``r_ref``: total area grows with n
    ``constant_area``  radii scaled so total dot area is constant across n
    ``random``         radii drawn uniformly from [r_min, r_max] (incidental cues)
    """

    def __init__(self, size: int = 32, r_ref: float = 2.5, r_min: float = 1.5, r_max: float = 3.5,
                 margin: float = 1.5, min_gap: float = 1.5):
        self.size = int(size)
        self.r_ref, self.r_min, self.r_max = r_ref, r_min, r_max
        self.margin, self.min_gap = margin, min_gap

    def _radii(self, n: int, mode: str, rng) -> np.ndarray:
        if mode == "constant_dot":
            return np.full(n, self.r_ref)
        if mode == "constant_area":
            # total area equal to that of 3 reference dots for every n
            return np.full(n, self.r_ref * np.sqrt(3.0 / n))
        if mode == "random":
            return rng.uniform(self.r_min, self.r_max, n)
        raise ValueError(f"unknown mode {mode!r}")

    def make(self, n: int, mode: str, rng: np.random.Generator, max_tries: int = 5000) -> DotArray:
        radii = self._radii(n, mode, rng)
        centres = []
        tries = 0
        while len(centres) < n:
            tries += 1
            if tries > max_tries:
                raise RuntimeError("could not place dots without overlap; enlarge the image")
            r = radii[len(centres)]
            lo, hi = self.margin + r, self.size - self.margin - r
            c = rng.uniform(lo, hi, 2)
            if all(np.hypot(*(c - c2)) >= r + radii[k] + self.min_gap for k, c2 in enumerate(centres)):
                centres.append(c)
        centres = np.array(centres)
        yy, xx = np.mgrid[0:self.size, 0:self.size] + 0.5
        img = np.zeros((self.size, self.size))
        # anti-aliased discs via 4x supersampling
        ss = 4
        sy, sx = np.mgrid[0:self.size * ss, 0:self.size * ss] / ss + 0.5 / ss
        hi_res = np.zeros((self.size * ss, self.size * ss))
        for (cx, cy), r in zip(centres, radii):
            hi_res[(sx - cx) ** 2 + (sy - cy) ** 2 <= r * r] = 1.0
        img = hi_res.reshape(self.size, ss, self.size, ss).mean(axis=(1, 3))
        area = float(img.sum())
        return DotArray(img, n, radii, centres, area, area / n, _hull_area(centres), mode)

    def dataset(self, numbers, mode: str, per_number: int, seed: int):
        rng = np.random.default_rng(seed)
        return [self.make(n, mode, rng) for n in numbers for _ in range(per_number)]


# ---------------------------------------------------------------- glyphs
# A small custom vocabulary of stroke glyphs on a unit square (x right, y down).
GLYPHS = {
    "bar": [((0.5, 0.1), (0.5, 0.9))],
    "hook": [((0.35, 0.1), (0.35, 0.9)), ((0.35, 0.9), (0.75, 0.9))],
    "tee": [((0.15, 0.15), (0.85, 0.15)), ((0.5, 0.15), (0.5, 0.9))],
    "cross": [((0.15, 0.15), (0.85, 0.85)), ((0.85, 0.15), (0.15, 0.85))],
    "plus": [((0.5, 0.1), (0.5, 0.9)), ((0.1, 0.5), (0.9, 0.5))],
    "vee": [((0.15, 0.15), (0.5, 0.85)), ((0.5, 0.85), (0.85, 0.15))],
    "zed": [((0.15, 0.15), (0.85, 0.15)), ((0.85, 0.15), (0.15, 0.85)), ((0.15, 0.85), (0.85, 0.85))],
    "box": [((0.2, 0.2), (0.8, 0.2)), ((0.8, 0.2), (0.8, 0.8)), ((0.8, 0.8), (0.2, 0.8)), ((0.2, 0.8), (0.2, 0.2))],
}


def render_glyph(name: str, size: int = 24, thickness: float = 0.09, rotation_deg: float = 0.0,
                 scale: float = 1.0, shift=(0.0, 0.0)) -> np.ndarray:
    """Render a stroke glyph with an optional affine jitter (for generalisation tests)."""
    strokes = GLYPHS[name]
    ss = 4
    yy, xx = (np.mgrid[0:size * ss, 0:size * ss] + 0.5) / (size * ss)
    th = np.deg2rad(rotation_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    img = np.zeros_like(xx)
    for p, q in strokes:
        p = R @ ((np.array(p) - 0.5) * scale) + 0.5 + np.array(shift)
        q = R @ ((np.array(q) - 0.5) * scale) + 0.5 + np.array(shift)
        d = q - p
        L2 = d @ d
        t = np.clip(((xx - p[0]) * d[0] + (yy - p[1]) * d[1]) / L2, 0, 1)
        dist = np.hypot(xx - (p[0] + t * d[0]), yy - (p[1] + t * d[1]))
        img = np.maximum(img, (dist <= thickness / 2).astype(float))
    return img.reshape(size, ss, size, ss).mean(axis=(1, 3))


# ------------------------------------------------------------- front end
class DoGRetina:
    """ON- and OFF-centre difference-of-Gaussians filters on a grid (artificial front end).

    Produces a non-negative feature vector (2 x grid x grid) suitable for a
    rate encoder.
    """

    def __init__(self, size: int = 32, grid: int = 8, sigma_c: float = 1.2, sigma_s: float = 3.0):
        self.size, self.grid = size, grid
        yy, xx = np.mgrid[0:size, 0:size] + 0.5
        centres = (np.arange(grid) + 0.5) * size / grid
        filt = []
        for cy in centres:
            for cx in centres:
                r2 = (xx - cx) ** 2 + (yy - cy) ** 2
                c = np.exp(-r2 / (2 * sigma_c ** 2)) / (2 * np.pi * sigma_c ** 2)
                s = np.exp(-r2 / (2 * sigma_s ** 2)) / (2 * np.pi * sigma_s ** 2)
                filt.append((c - s).ravel())
        self.filters = np.array(filt)

    def features(self, image: np.ndarray) -> np.ndarray:
        resp = self.filters @ image.ravel()
        return np.concatenate([np.maximum(resp, 0), np.maximum(-resp, 0)])


class RandomFeatureEncoder:
    """Artificial mapping from image features to channel activations (VPNs or PN types).

    Each of ``n_channels`` channels sums ``k`` distinct features chosen at random
    (fixed seed): an *artificial* receptive field, since the real optic-lobe
    pathway into the mushroom body is not modelled.  Activations are the drive
    divided by the channel's 99th percentile over a normalisation image set
    drawn from the training distribution (:meth:`fit`), times an optional
    gain, clipped to [0, 1].  A channel whose p99 is 0 is never active.
    """

    def __init__(self, n_features: int, n_channels: int, k: int = 8, seed: int = 0):
        if k > n_features:
            raise ValueError("k must not exceed the number of features")
        rng = np.random.default_rng(seed)
        self.rf = np.array([rng.choice(n_features, k, replace=False) for _ in range(n_channels)])
        self.n_features, self.n_channels, self.k, self.seed = n_features, n_channels, k, seed
        self.p99 = None

    def drive(self, features) -> np.ndarray:
        f = np.asarray(features, float)
        return f[..., self.rf].sum(axis=-1)

    def fit(self, features) -> "RandomFeatureEncoder":
        d = self.drive(np.asarray(features, float).reshape(-1, self.n_features))
        self.p99 = np.percentile(d, 99, axis=0)
        return self

    def activation(self, features, gain: float = 1.0) -> np.ndarray:
        if self.p99 is None:
            raise RuntimeError("call fit() on a normalisation set first")
        d = self.drive(features)
        safe = np.where(self.p99 > 0, self.p99, 1.0)
        a = np.where(self.p99 > 0, gain * d / safe, 0.0)
        return np.clip(a, 0.0, 1.0)

    def describe(self) -> dict:
        return {"n_features": self.n_features, "n_channels": self.n_channels, "k": self.k, "seed": self.seed,
                "normalisation": "per-channel 99th percentile of drive on the normalisation set"}
