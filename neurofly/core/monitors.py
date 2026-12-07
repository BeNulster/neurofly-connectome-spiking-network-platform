"""Recording devices: spikes, state variables, windowed spike counts, weights."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

__all__ = ["SpikeMonitor", "StateMonitor", "SpikeCounter", "WeightMonitor"]


class Monitor:
    def bind(self, net) -> None:
        self.net = net

    def record(self, step: int) -> None:  # pragma: no cover - interface
        raise NotImplementedError


class SpikeMonitor(Monitor):
    """Records every spike of a population as (step, batch, index) triples."""

    def __init__(self, pop, batch: Optional[Sequence[int]] = None):
        if not pop.spiking:
            raise ValueError("SpikeMonitor needs a spiking population")
        self.pop = pop
        self.batch_filter = None if batch is None else np.asarray(batch, dtype=np.int64)
        self._steps: list = []
        self._b: list = []
        self._i: list = []

    def record(self, step: int) -> None:
        spk = self.pop.spikes
        if self.batch_filter is not None:
            spk = spk[self.batch_filter]
        if not spk.any():
            return
        b, i = np.nonzero(spk)
        if self.batch_filter is not None:
            b = self.batch_filter[b]
        self._steps.append(np.full(b.size, step, dtype=np.int64))
        self._b.append(b)
        self._i.append(i)

    def clear(self) -> None:
        self._steps, self._b, self._i = [], [], []

    @property
    def steps(self) -> np.ndarray:
        return np.concatenate(self._steps) if self._steps else np.empty(0, dtype=np.int64)

    @property
    def t(self) -> np.ndarray:
        """Spike times in ms (Brian2 convention: time of the step the spike occurred in)."""
        return self.steps * self.net.dt

    @property
    def b(self) -> np.ndarray:
        return np.concatenate(self._b) if self._b else np.empty(0, dtype=np.int64)

    @property
    def i(self) -> np.ndarray:
        return np.concatenate(self._i) if self._i else np.empty(0, dtype=np.int64)

    def counts(self, t0: float | None = None, t1: float | None = None) -> np.ndarray:
        """Spike counts per (batch, neuron) within [t0, t1) ms."""
        t, b, i = self.t, self.b, self.i
        m = np.ones(t.shape, bool)
        if t0 is not None:
            m &= t >= t0 - 1e-9
        if t1 is not None:
            m &= t < t1 - 1e-9
        out = np.zeros((self.net.batch, self.pop.n), dtype=np.int64)
        np.add.at(out, (b[m], i[m]), 1)
        return out

    def spike_trains(self, batch: int = 0) -> dict[int, np.ndarray]:
        t, b, i = self.t, self.b, self.i
        m = b == batch
        out: dict[int, np.ndarray] = {}
        for k in np.unique(i[m]):
            out[int(k)] = np.sort(t[m][i[m] == k])
        return out


class StateMonitor(Monitor):
    """Records a state variable (e.g. ``"v"``) of selected neurons every ``every`` steps."""

    def __init__(self, pop, var: str = "v", index: Optional[Sequence[int]] = None,
                 batch: Optional[Sequence[int]] = None, every: int = 1):
        self.pop, self.var = pop, var
        self.index = None if index is None else np.asarray(index, dtype=np.int64)
        self.batch_sel = None if batch is None else np.asarray(batch, dtype=np.int64)
        self.every = int(every)
        self._t: list = []
        self._x: list = []

    def record(self, step: int) -> None:
        if step % self.every:
            return
        x = getattr(self.pop, self.var)
        if x.ndim == 3:  # channel arrays (C, B, n) -> sum over channels
            x = x.sum(axis=0)
        if self.batch_sel is not None:
            x = x[self.batch_sel]
        if self.index is not None:
            x = x[:, self.index]
        self._t.append(step)
        self._x.append(np.array(x, copy=True))

    def clear(self) -> None:
        self._t, self._x = [], []

    @property
    def t(self) -> np.ndarray:
        """Times (ms) at the *end* of each recorded step (state after the update)."""
        return (np.asarray(self._t) + 1) * self.net.dt

    @property
    def values(self) -> np.ndarray:
        """Array (T, B, k)."""
        return np.stack(self._x) if self._x else np.empty((0, 0, 0))


class SpikeCounter(Monitor):
    """Cheap running spike counts per (batch, neuron); call :meth:`reset` to start a window."""

    def __init__(self, pop):
        self.pop = pop

    def bind(self, net) -> None:
        super().bind(net)
        self.counts = np.zeros((net.batch, self.pop.n), dtype=np.int64)

    def record(self, step: int) -> None:
        s = self.pop.spikes
        if s.any():
            self.counts += s

    def reset(self) -> None:
        self.counts[:] = 0


class WeightMonitor(Monitor):
    """Snapshots of a plastic projection's weights, taken on demand (``snapshot(label)``)."""

    def __init__(self, projection):
        self.proj = projection
        self.labels: list[str] = []
        self.snapshots: list[np.ndarray] = []

    def record(self, step: int) -> None:
        return None

    def snapshot(self, label: str) -> None:
        self.labels.append(label)
        self.snapshots.append(np.array(self.proj.w, copy=True))
