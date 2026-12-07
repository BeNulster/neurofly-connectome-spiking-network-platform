"""Translate stimulus features into neural input (rate codes for Poisson populations)."""
from __future__ import annotations

import numpy as np

__all__ = ["RateEncoder"]


class RateEncoder:
    """Linear rate code: rate = baseline + (max_rate - baseline) * clip(feature, 0, 1).

    ``channel_of_neuron`` maps every input neuron to a feature channel (e.g.
    each PN to its glomerular type); features have shape (..., n_channels).
    """

    def __init__(self, channel_of_neuron, baseline_hz: float = 5.0, max_rate_hz: float = 100.0):
        self.channel_of_neuron = np.asarray(channel_of_neuron, dtype=np.int64)
        self.baseline_hz = float(baseline_hz)
        self.max_rate_hz = float(max_rate_hz)

    def rates(self, features) -> np.ndarray:
        f = np.clip(np.asarray(features, dtype=float), 0.0, 1.0)
        per_neuron = f[..., self.channel_of_neuron]
        return self.baseline_hz + (self.max_rate_hz - self.baseline_hz) * per_neuron

    def silent(self, batch: int) -> np.ndarray:
        return np.full((batch, self.channel_of_neuron.size), self.baseline_hz)
