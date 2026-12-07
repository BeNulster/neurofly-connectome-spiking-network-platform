"""Neuron population models.

Conventions (used everywhere in NEUROFLY):

* time in milliseconds (ms), membrane potential in millivolts (mV), rates in Hz;
* every state array has shape ``(batch, n)``: the leading *batch* axis holds
  independent replicates (different random seeds, stimuli or experimental
  conditions) that share one circuit structure;
* synaptic input is *current-based* and expressed in voltage units: a synaptic
  "drive" ``g`` (mV) is the steady-state depolarisation the synaptic current
  would produce in a passive membrane.  This is the formulation of the
  whole-brain Drosophila LIF model of Shiu et al. (2024, Nature 634:210),
  ``dv/dt = (v_0 - v + g) / t_mbr``, ``dg/dt = -g / tau``.

Update order inside one time step mirrors Brian2's default schedule
(state update -> threshold -> synaptic propagation -> reset) so that the engine
can be cross-validated spike-for-spike against Brian2 (see tests).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

__all__ = [
    "Channel",
    "LIFParams",
    "AdExParams",
    "GradedParams",
    "Population",
    "LIFPopulation",
    "AdExPopulation",
    "GradedPopulation",
    "PoissonPopulation",
    "SpikeGeneratorPopulation",
]


def brian_timestep(t: float, dt: float) -> int:
    """Number of whole time steps in ``t`` using Brian2's ``timestep`` convention."""
    return int(np.floor((t + 1e-3 * dt) / dt))


@dataclass(frozen=True)
class Channel:
    """An exponentially decaying synaptic input channel.

    Attributes
    ----------
    name : identifier used by projections (e.g. ``"syn"``, ``"gaba_b"``).
    tau  : decay time constant in ms.
    """

    name: str
    tau: float


@dataclass(frozen=True)
class LIFParams:
    """Parameters of a current-based leaky integrate-and-fire neuron.

    Defaults are the published Drosophila whole-brain values used by
    Shiu et al. (2024) (resting/reset -52 mV, threshold -45 mV, tau_m 20 ms,
    refractory 2.2 ms, synaptic tau 5 ms; sources listed in
    ``neurofly.biodata.parameters``).

    Two switches control a modelling choice where the published model differs
    from a textbook LIF:

    reset_channels_on_spike
        Shiu et al. set ``g = 0`` at each spike.
    freeze_channels_when_refractory
        Shiu et al. hold ``g`` (not only ``v``) constant during the refractory
        period ("unless refractory" on both equations).

    drop_input_when_refractory
        synaptic input arriving during refractoriness is discarded (a
        side-effect of Brian2's ``(unless refractory)`` flag on ``g``).

    All three are ``False`` by default (synaptic currents are a property of
    the synapse and keep decaying regardless of postsynaptic spiking);
    :meth:`shiu2024` returns the exact published variant.
    """

    v_rest: float = -52.0
    v_reset: float = -52.0
    v_th: float = -45.0
    tau_m: float = 20.0
    t_ref: float = 2.2
    channels: tuple[Channel, ...] = (Channel("syn", 5.0),)
    reset_channels_on_spike: bool = False
    freeze_channels_when_refractory: bool = False
    drop_input_when_refractory: bool = False

    @staticmethod
    def shiu2024() -> "LIFParams":
        """Exact semantics of the published Brian2 model (Shiu et al. 2024).

        Because ``g`` carries Brian2's ``(unless refractory)`` flag there, Brian2
        also discards synaptic increments to ``g`` that arrive while the target
        is refractory (verified from Brian2's generated code); this preset
        reproduces that behaviour so results can be compared spike-for-spike.
        """
        return LIFParams(
            channels=(Channel("syn", 5.0),),
            reset_channels_on_spike=True,
            freeze_channels_when_refractory=True,
            drop_input_when_refractory=True,
        )


@dataclass(frozen=True)
class AdExParams:
    """Adaptive exponential integrate-and-fire (Brette & Gerstner 2005).

    Units: C pF, g_L and a nS, b pA, voltages mV, times ms.  Defaults are the
    regular-spiking parameters of Brette & Gerstner (2005), as used in the
    Brian2 AdEx example.  Integrated with forward Euler (matches Brian2's
    ``method='euler'``); use dt <= 0.1 ms.
    """

    C: float = 281.0
    g_L: float = 30.0
    E_L: float = -70.6
    V_T: float = -50.4
    delta_T: float = 2.0
    tau_w: float = 144.0
    a: float = 4.0
    b: float = 80.5
    V_r: float = -70.6
    V_peak: float = -40.4  # V_T + 5 * delta_T
    t_ref: float = 0.0
    channels: tuple[Channel, ...] = (Channel("syn", 5.0),)


@dataclass(frozen=True)
class GradedParams:
    """Non-spiking (graded-potential) neuron.

    Some Drosophila neurons do not fire action potentials, notably the APL
    neuron that provides feedback inhibition to Kenyon cells (Amin et al.
    2020, eLife 9:e56954).  The membrane integrates input like a passive LIF;
    its transmitter *release* is a rectified, saturating function of
    depolarisation, expressed in spike-equivalents per ms so that graded and
    spiking synapses share one weight scale (mV per spike-equivalent).
    """

    v_rest: float = -52.0
    tau_m: float = 20.0
    v_release: float = -52.0
    gain: float = 0.05        # (spike-equivalents / ms) per mV above v_release
    r_max: float = 1.0        # saturation (spike-equivalents / ms)
    channels: tuple[Channel, ...] = (Channel("syn", 5.0),)


class Population:
    """Base class.  Subclasses implement integrate / threshold / reset."""

    spiking: bool = True

    def __init__(self, name: str, n: int):
        if n <= 0:
            raise ValueError("population size must be positive")
        self.name = str(name)
        self.n = int(n)
        self.net = None
        self.channel_names: tuple[str, ...] = ()
        self.meta: dict = {}

    # -- lifecycle -------------------------------------------------------
    def bind(self, net) -> None:
        self.net = net
        self.B = net.batch
        self.dt = net.dt
        self.dtype = net.dtype
        self.rng = net.rng_for(self.name)
        self.spikes = np.zeros((self.B, self.n), dtype=bool)
        self.allocate()

    def allocate(self) -> None:  # pragma: no cover - trivial default
        pass

    def reset_state(self) -> None:
        self.spikes[:] = False

    # -- per-step hooks ---------------------------------------------------
    def integrate(self, step: int) -> None:
        pass

    def threshold(self, step: int) -> None:
        pass

    def reset(self) -> None:
        pass

    # -- inputs ------------------------------------------------------------
    def input_gate(self):
        """Boolean (B, n) mask of neurons currently accepting synaptic input, or None (all)."""
        return None

    def channel_index(self, name: str | None) -> int:
        if not self.channel_names:
            raise ValueError(f"population {self.name!r} has no synaptic input channels")
        if name is None:
            return 0
        try:
            return self.channel_names.index(name)
        except ValueError as exc:
            raise ValueError(
                f"population {self.name!r} has no channel {name!r}; available: {self.channel_names}"
            ) from exc

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r}, n={self.n})"


def _exp_propagators(dt: float, tau_m: float, taus: Sequence[float]):
    """Exact propagator coefficients for tau_m du/dt = -u + sum_k g_k, dg_k/dt = -g_k/tau_k."""
    em = np.exp(-dt / tau_m)
    eg, pg = [], []
    for tau in taus:
        e = np.exp(-dt / tau)
        eg.append(e)
        if np.isclose(tau, tau_m):
            pg.append((dt / tau_m) * em)
        else:
            pg.append(tau / (tau - tau_m) * (e - em))
    return em, np.asarray(eg), np.asarray(pg)


class LIFPopulation(Population):
    """Current-based LIF population integrated *exactly* (Rotter & Diesmann 1999).

    State: ``v`` (B, n) mV, ``g`` (C, B, n) mV per channel, ``drive`` (B, n)
    constant external input in mV (R*I), ``last_spike`` (B, n) step index.
    """

    def __init__(self, name: str, n: int, params: LIFParams | None = None, v_init: float | None = None):
        super().__init__(name, n)
        self.params = params or LIFParams()
        self.v_init = self.params.v_rest if v_init is None else float(v_init)
        self.channel_names = tuple(c.name for c in self.params.channels)

    def allocate(self) -> None:
        p, B, n = self.params, self.B, self.n
        self.v = np.full((B, n), self.v_init, dtype=self.dtype)
        self.g = np.zeros((len(p.channels), B, n), dtype=self.dtype)
        self.drive = np.zeros((B, n), dtype=self.dtype)
        self.last_spike = np.full((B, n), -(10**9), dtype=np.int64)
        self.n_ref = brian_timestep(p.t_ref, self.dt)
        self._em, self._eg, self._pg = _exp_propagators(self.dt, p.tau_m, [c.tau for c in p.channels])
        self._eg = self._eg.astype(self.dtype)[:, None, None]
        self._pg = self._pg.astype(self.dtype)
        self._not_ref = np.ones((B, n), dtype=bool)

    def reset_state(self) -> None:
        super().reset_state()
        self.v[:] = self.v_init
        self.g[:] = 0.0
        self.last_spike[:] = -(10**9)
        self._not_ref[:] = True

    def integrate(self, step: int) -> None:
        p = self.params
        u = self.v - p.v_rest
        u_new = self.drive + (u - self.drive) * self._em
        if self.g.shape[0] == 1:
            u_new += self._pg[0] * self.g[0]
        else:
            u_new += np.tensordot(self._pg, self.g, axes=1)
        g_new = self.g * self._eg
        if self.n_ref > 0:
            nr = (step - self.last_spike) >= self.n_ref
            self._not_ref = nr
            if nr.all():
                self.v = u_new + p.v_rest
                self.g = g_new
            else:
                self.v = np.where(nr, u_new + p.v_rest, self.v)
                self.g = np.where(nr[None], g_new, self.g) if p.freeze_channels_when_refractory else g_new
        else:
            self.v = u_new + p.v_rest
            self.g = g_new

    def threshold(self, step: int) -> None:
        spk = self.v > self.params.v_th
        if self.n_ref > 0:
            spk &= self._not_ref
        self.spikes = spk
        if spk.any():
            self.last_spike[spk] = step
            if self.n_ref > 0:
                self._not_ref = self._not_ref & ~spk

    def input_gate(self):
        if self.params.drop_input_when_refractory and self.n_ref > 0:
            return self._not_ref
        return None

    def reset(self) -> None:
        spk = self.spikes
        if spk.any():
            self.v[spk] = self.params.v_reset
            if self.params.reset_channels_on_spike:
                self.g[:, spk] = 0.0


class AdExPopulation(Population):
    """Adaptive exponential IF population (forward Euler, Brian2-compatible)."""

    def __init__(self, name: str, n: int, params: AdExParams | None = None):
        super().__init__(name, n)
        self.params = params or AdExParams()
        self.channel_names = tuple(c.name for c in self.params.channels)

    def allocate(self) -> None:
        p, B, n = self.params, self.B, self.n
        self.v = np.full((B, n), p.E_L, dtype=self.dtype)
        self.w = np.zeros((B, n), dtype=self.dtype)          # adaptation current, pA
        self.g = np.zeros((len(p.channels), B, n), dtype=self.dtype)
        self.drive = np.zeros((B, n), dtype=self.dtype)       # mV equivalent (I / g_L)
        self.last_spike = np.full((B, n), -(10**9), dtype=np.int64)
        self.n_ref = brian_timestep(p.t_ref, self.dt)
        self._taus = np.array([c.tau for c in p.channels], dtype=self.dtype)[:, None, None]
        self._not_ref = np.ones((B, n), dtype=bool)

    def set_current_pA(self, current) -> None:
        """Set a constant injected current in pA (converted to mV drive)."""
        self.drive[...] = np.asarray(current, dtype=self.dtype) / self.params.g_L

    def reset_state(self) -> None:
        super().reset_state()
        self.v[:] = self.params.E_L
        self.w[:] = 0.0
        self.g[:] = 0.0
        self.last_spike[:] = -(10**9)
        self._not_ref[:] = True

    def integrate(self, step: int) -> None:
        p, dt = self.params, self.dt
        v, w = self.v, self.w
        i_syn = p.g_L * (self.g.sum(axis=0) + self.drive)                       # pA
        expo = p.g_L * p.delta_T * np.exp(np.minimum((v - p.V_T) / p.delta_T, 30.0))
        dv = (p.g_L * (p.E_L - v) + expo + i_syn - w) / p.C                     # mV/ms
        dw = (p.a * (v - p.E_L) - w) / p.tau_w                                   # pA/ms
        v_new = v + dt * dv
        if self.n_ref > 0:
            nr = (step - self.last_spike) >= self.n_ref
            self._not_ref = nr
            v_new = np.where(nr, v_new, v)
        self.v = v_new
        self.w = w + dt * dw
        self.g = self.g - dt * self.g / self._taus

    def threshold(self, step: int) -> None:
        spk = self.v > self.params.V_peak
        if self.n_ref > 0:
            spk &= self._not_ref
        self.spikes = spk
        if spk.any():
            self.last_spike[spk] = step

    def reset(self) -> None:
        spk = self.spikes
        if spk.any():
            self.v[spk] = self.params.V_r
            self.w[spk] += self.params.b


class GradedPopulation(Population):
    """Non-spiking neurons with graded, rectified transmitter release."""

    spiking = False

    def __init__(self, name: str, n: int, params: GradedParams | None = None):
        super().__init__(name, n)
        self.params = params or GradedParams()
        self.channel_names = tuple(c.name for c in self.params.channels)

    def allocate(self) -> None:
        p, B, n = self.params, self.B, self.n
        self.v = np.full((B, n), p.v_rest, dtype=self.dtype)
        self.g = np.zeros((len(p.channels), B, n), dtype=self.dtype)
        self.drive = np.zeros((B, n), dtype=self.dtype)
        self.release = np.zeros((B, n), dtype=self.dtype)
        self._em, eg, pg = _exp_propagators(self.dt, p.tau_m, [c.tau for c in p.channels])
        self._eg = eg.astype(self.dtype)[:, None, None]
        self._pg = pg.astype(self.dtype)

    def reset_state(self) -> None:
        super().reset_state()
        self.v[:] = self.params.v_rest
        self.g[:] = 0.0
        self.release[:] = 0.0

    def integrate(self, step: int) -> None:
        p = self.params
        u = self.v - p.v_rest
        u_new = self.drive + (u - self.drive) * self._em + np.tensordot(self._pg, self.g, axes=1)
        self.g = self.g * self._eg
        self.v = u_new + p.v_rest
        self.release = np.minimum(p.gain * np.maximum(self.v - p.v_release, 0.0), p.r_max)


class PoissonPopulation(Population):
    """Independent Poisson spike sources with settable per-replicate rates (Hz)."""

    def __init__(self, name: str, n: int, rate: float = 0.0):
        super().__init__(name, n)
        self._init_rate = float(rate)

    def allocate(self) -> None:
        self.rates = np.full((self.B, self.n), self._init_rate, dtype=self.dtype)

    def set_rates(self, rates) -> None:
        r = np.asarray(rates, dtype=self.dtype)
        if np.any(r < 0):
            raise ValueError("rates must be non-negative")
        self.rates[...] = r

    def threshold(self, step: int) -> None:
        if not self.rates.any():
            self.spikes = np.zeros((self.B, self.n), dtype=bool)
            return
        p = self.rates * (self.dt * 1e-3)
        self.spikes = self.rng.random((self.B, self.n)) < p


class SpikeGeneratorPopulation(Population):
    """Emits spikes at prescribed times (ms).

    ``set_spikes(times, indices, batch=None)``; times are rounded to the
    nearest time step relative to the network's current step at the time of
    the call (i.e. times are *relative to now*).
    """

    def __init__(self, name: str, n: int):
        super().__init__(name, n)
        self._schedule: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def set_spikes(self, times, indices, batch=None) -> None:
        times = np.asarray(times, dtype=float)
        indices = np.asarray(indices, dtype=np.int64)
        batch = np.zeros_like(indices) if batch is None else np.asarray(batch, dtype=np.int64)
        if not (len(times) == len(indices) == len(batch)):
            raise ValueError("times, indices and batch must have equal length")
        if len(indices) and (indices.max() >= self.n or indices.min() < 0):
            raise ValueError("spike index out of range")
        offset = self.net.step_count if self.net is not None else 0
        steps = np.round(times / self.dt).astype(np.int64) + offset
        self._schedule = {}
        for s in np.unique(steps):
            m = steps == s
            self._schedule[int(s)] = (batch[m], indices[m])

    def threshold(self, step: int) -> None:
        spk = np.zeros((self.B, self.n), dtype=bool)
        ev = self._schedule.get(step)
        if ev is not None:
            spk[ev[0], ev[1]] = True
        self.spikes = spk
