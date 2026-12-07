"""Neuromodulatory signals (e.g. dopamine) delivered to synaptic compartments."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

__all__ = ["Neuromodulator"]


class Neuromodulator:
    """A diffuse modulatory signal released by a spiking source population.

    In the Drosophila mushroom body, dopaminergic neurons (DANs) innervate
    discrete axonal *compartments* of the Kenyon cells, each matched to one or
    a few output neurons (MBONs) (Aso et al. 2014, eLife 3:e04577).  Here a
    compartment is any group of plastic synapses sharing one modulatory
    signal.

    Parameters
    ----------
    name : identifier.
    source : spiking population releasing the modulator (e.g. DANs).
    mapping : array (n_source, n_compartments); entry [k, c] is the amount of
        modulator compartment c receives per spike of source neuron k.
    tau : decay time constant (ms) of the modulator level.
    compartment_names : optional labels.

    State (per replicate): ``level`` (B, C) decaying concentration-like trace
    and ``events`` (B, C) modulator released during the current step.
    """

    def __init__(self, name: str, source, mapping, tau: float = 300.0,
                 compartment_names: Optional[Sequence[str]] = None, meta: Optional[dict] = None):
        mapping = np.asarray(mapping, dtype=float)
        if mapping.ndim != 2 or mapping.shape[0] != source.n:
            raise ValueError("mapping must have shape (source.n, n_compartments)")
        if not source.spiking:
            raise ValueError("modulator source must be a spiking population")
        self.name = name
        self.source = source
        self.mapping = mapping
        self.n_comp = mapping.shape[1]
        self.tau = float(tau)
        self.compartment_names = list(compartment_names) if compartment_names is not None else [
            f"c{k}" for k in range(self.n_comp)]
        self.meta = dict(meta or {})

    def bind(self, net) -> None:
        self.net = net
        self.level = np.zeros((net.batch, self.n_comp), dtype=net.dtype)
        self.events = np.zeros((net.batch, self.n_comp), dtype=net.dtype)
        self._decay = np.exp(-net.dt / self.tau)
        self._map = self.mapping.astype(net.dtype)

    def reset_state(self) -> None:
        self.level[:] = 0.0
        self.events[:] = 0.0

    def update(self, step: int) -> None:
        self.level *= self._decay
        s = self.source.spikes
        if s.any():
            self.events = s.astype(self.level.dtype) @ self._map
            self.level += self.events
        elif self.events.any():
            self.events[:] = 0.0

    def describe(self) -> dict:
        return {"name": self.name, "source": self.source.name, "n_compartments": self.n_comp,
                "tau_ms": self.tau, "compartments": self.compartment_names, "meta": self.meta}
