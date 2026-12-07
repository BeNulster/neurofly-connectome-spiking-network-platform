"""Synaptic plasticity rules.

All rules act on a plastic :class:`~neurofly.core.Projection` whose weights
(B, n_syn) are non-negative magnitudes in mV per spike.  Every weight change
is accumulated into per-replicate counters that the network flushes into its
``learning_log`` at the end of each labelled run segment, so learning is
always measurable after the fact.

Rules
-----
STDP
    Pair-based spike-timing-dependent plasticity with all-to-all traces
    (Song, Miller & Abbott 2000; Bi & Poo 1998).  Event ordering matches
    Brian2's classic STDP example so results can be cross-checked.
HebbianCoincidence
    Symmetric "fire together, wire together" potentiation within a
    coincidence window, with optional slow decay back to baseline.
DopamineSTDP
    Three-factor rule for Kenyon cell -> MBON synapses: the *order* of
    presynaptic (KC) activity and dopamine decides the sign of plasticity.
    KC-before-dopamine depresses, dopamine-before-KC potentiates, as reported
    for forward vs backward pairing by Handler et al. (2019, Cell 178:60);
    depression of KC->MBON transmission by KC-dopamine pairing was shown by
    Hige et al. (2015, Neuron 88:985).  Time constants are model assumptions.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..core.projections import gather_rows

__all__ = ["PlasticityRule", "STDP", "HebbianCoincidence", "DopamineSTDP"]


class PlasticityRule:
    """Base class: bounds, per-replicate enable mask, recovery, bookkeeping.

    Parameters
    ----------
    projection : plastic projection the rule modifies.
    w_min : lower bound (scalar).
    w_max : upper bound: scalar, per-synapse array, or ``None`` for
        ``w_max_factor * w0`` (per synapse).
    w_max_factor : used when ``w_max`` is None.
    multiplicative : soft bounds (depression proportional to w - w_min,
        potentiation proportional to w_max - w) instead of additive + clipping.
    recovery_tau : if given (ms), weights relax back towards their initial
        values w0 with this time constant (passive forgetting / homeostatic
        recovery).  Applied exactly every ``recovery_every`` ms and over
        :meth:`elapse` intervals.
    """

    name = "rule"

    def __init__(self, projection, w_min: float = 0.0, w_max=None, w_max_factor: float = 2.0,
                 multiplicative: bool = False, recovery_tau: Optional[float] = None,
                 recovery_every: float = 10.0):
        if not projection.plastic:
            raise ValueError(f"projection {projection.name!r} is not plastic")
        if np.any(projection.w0 < 0):
            raise ValueError("plasticity rules expect non-negative weight magnitudes")
        self.projection = projection
        self.w_min = float(w_min)
        self._w_max_arg = w_max
        self.w_max_factor = float(w_max_factor)
        self.multiplicative = bool(multiplicative)
        self.recovery_tau = recovery_tau
        self.recovery_every = float(recovery_every)

    # -------------------------------------------------------------- setup
    def bind(self, net) -> None:
        self.net = net
        pr = self.projection
        if self._w_max_arg is None:
            self.w_max = (self.w_max_factor * pr.w0).astype(net.dtype)
        else:
            self.w_max = np.broadcast_to(np.asarray(self._w_max_arg, dtype=net.dtype), (pr.n_syn,)).copy()
        self.mask = np.ones(net.batch, dtype=net.dtype)
        self._acc_pos = np.zeros(net.batch)
        self._acc_neg = np.zeros(net.batch)
        self._n_pos = np.zeros(net.batch, dtype=np.int64)
        self._n_neg = np.zeros(net.batch, dtype=np.int64)
        self._rec_steps = max(1, int(round(self.recovery_every / net.dt)))
        self.allocate()

    def allocate(self) -> None:
        pass

    def set_enabled(self, mask) -> None:
        """Per-replicate switch (1 = plastic, 0 = frozen); used for no-plasticity controls."""
        self.mask[:] = np.broadcast_to(np.asarray(mask, dtype=self.mask.dtype), self.mask.shape)

    def reset_traces(self) -> None:
        pass

    # ------------------------------------------------------------ helpers
    def _apply(self, b_rep: np.ndarray, syn: np.ndarray, dw: np.ndarray) -> None:
        """Add dw to w[b_rep, syn] respecting bounds and the enable mask; log it."""
        if dw.size == 0:
            return
        dw = dw * self.mask[b_rep]
        w = self.projection.w
        old = w[b_rep, syn]
        new = np.clip(old + dw, self.w_min, self.w_max[syn])
        w[b_rep, syn] = new
        delta = new - old
        pos = delta > 0
        neg = delta < 0
        if pos.any():
            np.add.at(self._acc_pos, b_rep[pos], delta[pos])
            np.add.at(self._n_pos, b_rep[pos], 1)
        if neg.any():
            np.add.at(self._acc_neg, b_rep[neg], delta[neg])
            np.add.at(self._n_neg, b_rep[neg], 1)

    def _recover(self, duration: float) -> None:
        if self.recovery_tau is None:
            return
        f = np.exp(-duration / self.recovery_tau)
        w = self.projection.w
        w0 = self.projection.w0
        w[...] = w0 + (w - w0) * f

    def step(self, step: int) -> None:
        self.update(step)
        if self.recovery_tau is not None and (step + 1) % self._rec_steps == 0:
            self._recover(self._rec_steps * self.net.dt)

    def update(self, step: int) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def elapse(self, duration: float) -> None:
        self._recover(duration)

    # -------------------------------------------------------- bookkeeping
    def pop_summary(self) -> dict:
        out = {
            "projection": self.projection.name,
            "rule": self.name,
            "sum_dw_pos": self._acc_pos.tolist(),
            "sum_dw_neg": self._acc_neg.tolist(),
            "n_potentiation_updates": self._n_pos.tolist(),
            "n_depression_updates": self._n_neg.tolist(),
        }
        self._acc_pos[:] = 0
        self._acc_neg[:] = 0
        self._n_pos[:] = 0
        self._n_neg[:] = 0
        return out

    def describe(self) -> dict:
        d = {k: v for k, v in vars(self).items()
             if isinstance(v, (int, float, bool, str, type(None))) and not k.startswith("_")}
        d["rule"] = self.name
        d["projection"] = self.projection.name
        return d


class STDP(PlasticityRule):
    """Pair-based STDP with all-to-all trace interactions.

    For a pre spike arriving at t_pre and a post spike at t_post, the weight
    change is ``+A_plus * exp(-(t_post - t_pre)/tau_plus)`` if t_post >= t_pre and
    ``-A_minus * exp(-(t_pre - t_post)/tau_minus)`` otherwise (additive mode).
    Presynaptic timing is the spike's *arrival* at the synapse (after the
    projection delay), as in Brian2.
    """

    name = "stdp"

    def __init__(self, projection, A_plus: float = 0.01, A_minus: float = 0.0105,
                 tau_plus: float = 20.0, tau_minus: float = 20.0, w_max=1.0, **kw):
        super().__init__(projection, w_max=w_max, **kw)
        self.A_plus, self.A_minus = float(A_plus), float(A_minus)
        self.tau_plus, self.tau_minus = float(tau_plus), float(tau_minus)

    def allocate(self) -> None:
        pr, B = self.projection, self.net.batch
        self.apre = np.zeros((B, pr.pre.n), dtype=self.net.dtype)
        self.apost = np.zeros((B, pr.post.n), dtype=self.net.dtype)
        self._dpre = np.exp(-self.net.dt / self.tau_plus)
        self._dpost = np.exp(-self.net.dt / self.tau_minus)

    def reset_traces(self) -> None:
        self.apre[:] = 0
        self.apost[:] = 0

    def _depress_on_pre(self, b, i, syn, b_rep) -> None:
        pr = self.projection
        x = self.apost[b_rep, pr.post_idx[syn]]
        nz = x > 0
        if nz.any():
            bs, ss = b_rep[nz], syn[nz]
            scale = (pr.w[bs, ss] - self.w_min) if self.multiplicative else 1.0
            self._apply(bs, ss, -self.A_minus * x[nz] * scale)

    def _potentiate_on_post(self, bpost, j) -> None:
        pr = self.projection
        idx, counts = gather_rows(pr.post_indptr, j)
        if idx.size == 0:
            return
        syn = pr.post_order[idx]
        b_rep = np.repeat(bpost, counts)
        y = self.apre[b_rep, pr.pre_idx[syn]]
        nz = y > 0
        if nz.any():
            bs, ss = b_rep[nz], syn[nz]
            scale = (self.w_max[ss] - pr.w[bs, ss]) if self.multiplicative else 1.0
            self._apply(bs, ss, self.A_plus * y[nz] * scale)

    def update(self, step: int) -> None:
        pr = self.projection
        self.apre *= self._dpre
        self.apost *= self._dpost
        ev = pr.last_events
        if ev is not None:
            b, i, syn, b_rep = ev
            self.apre[b, i] += 1.0
            if syn.size:
                self._depress_on_pre(b, i, syn, b_rep)
        post_spk = pr.post.spikes
        if post_spk.any():
            bpost, j = np.nonzero(post_spk)
            self._potentiate_on_post(bpost, j)
            self.apost[bpost, j] += 1.0


class HebbianCoincidence(STDP):
    """Symmetric Hebbian potentiation for near-coincident pre/post spikes.

    Both orders potentiate (amplitude ``A``, window ``tau``); with
    ``recovery_tau`` set, weights decay back to baseline, giving a simple
    use-it-or-lose-it Hebbian memory.
    """

    name = "hebbian"

    def __init__(self, projection, A: float = 0.01, tau: float = 20.0, w_max=1.0, **kw):
        super().__init__(projection, A_plus=A, A_minus=0.0, tau_plus=tau, tau_minus=tau, w_max=w_max, **kw)
        self.A = float(A)

    def _depress_on_pre(self, b, i, syn, b_rep) -> None:
        pr = self.projection
        x = self.apost[b_rep, pr.post_idx[syn]]
        nz = x > 0
        if nz.any():
            bs, ss = b_rep[nz], syn[nz]
            scale = (self.w_max[ss] - pr.w[bs, ss]) if self.multiplicative else 1.0
            self._apply(bs, ss, self.A * x[nz] * scale)


class DopamineSTDP(PlasticityRule):
    """Dopamine-timing-dependent plasticity at KC -> MBON synapses.

    Each synapse belongs to a modulatory compartment (``syn_compartment``,
    -1 = not modulated).  With ``x`` an eligibility trace of presynaptic
    arrivals (time constant ``tau_pre``) and ``D`` the compartment's dopamine
    level (time constant set by the :class:`Neuromodulator`):

    * on each dopamine release event in compartment c (amount e):
      ``dw = -A_dep * e * x_pre * f_dep(w)``   (KC activity *preceded* dopamine)
    * on each presynaptic spike arrival:
      ``dw = +A_pot * D_c * f_pot(w)``           (dopamine *preceded* KC activity)

    with soft bounds f_dep = w - w_min, f_pot = w_max - w when
    ``multiplicative`` (default True).  Postsynaptic (MBON) activity plays no
    role, consistent with plasticity induced by KC-DAN pairing without MBON
    spiking (Hige et al. 2015).
    """

    name = "dopamine_stdp"

    def __init__(self, projection, modulator, syn_compartment, tau_pre: float = 300.0,
                 A_dep: float = 0.02, A_pot: float = 0.005, multiplicative: bool = True, **kw):
        super().__init__(projection, multiplicative=multiplicative, **kw)
        syn_compartment = np.asarray(syn_compartment, dtype=np.int64)
        if syn_compartment.shape != (projection.n_syn,):
            raise ValueError("syn_compartment must have one entry per synapse (projection order)")
        if syn_compartment.max(initial=-1) >= modulator.n_comp:
            raise ValueError("compartment index out of range for modulator")
        self.modulator = modulator
        self.syn_comp = syn_compartment
        self.tau_pre = float(tau_pre)
        self.A_dep, self.A_pot = float(A_dep), float(A_pot)
        self.syn_by_comp = [np.flatnonzero(syn_compartment == c) for c in range(modulator.n_comp)]

    def allocate(self) -> None:
        pr = self.projection
        self.x = np.zeros((self.net.batch, pr.pre.n), dtype=self.net.dtype)
        self._dx = np.exp(-self.net.dt / self.tau_pre)
        self._comp_safe = np.where(self.syn_comp >= 0, self.syn_comp, 0)
        self._modulated = self.syn_comp >= 0

    def reset_traces(self) -> None:
        self.x[:] = 0.0

    def update(self, step: int) -> None:
        pr, mod = self.projection, self.modulator
        self.x *= self._dx
        # (1) dopamine events depress synapses with recent presynaptic activity
        ev = mod.events
        if ev.any():
            bb, cc = np.nonzero(ev)
            for b, c in zip(bb, cc):
                syn = self.syn_by_comp[c]
                if syn.size == 0:
                    continue
                xs = self.x[b, pr.pre_idx[syn]]
                nz = xs > 0
                if not nz.any():
                    continue
                s = syn[nz]
                bs = np.full(s.size, b, dtype=np.int64)
                scale = (pr.w[b, s] - self.w_min) if self.multiplicative else 1.0
                self._apply(bs, s, -self.A_dep * ev[b, c] * xs[nz] * scale)
        # (2) presynaptic arrivals during elevated dopamine potentiate
        pe = pr.last_events
        if pe is not None:
            b, i, syn, b_rep = pe
            if syn.size and mod.level.any():
                keep = self._modulated[syn]
                syn_k, b_k = syn[keep], b_rep[keep]
                lvl = mod.level[b_k, self._comp_safe[syn_k]]
                nz = lvl > 0
                if nz.any():
                    s, bs = syn_k[nz], b_k[nz]
                    scale = (self.w_max[s] - pr.w[bs, s]) if self.multiplicative else 1.0
                    self._apply(bs, s, self.A_pot * lvl[nz] * scale)
            self.x[b, i] += 1.0

    def describe(self) -> dict:
        d = super().describe()
        d["modulator"] = self.modulator.name
        d["n_modulated_synapses"] = int(self._modulated.sum()) if hasattr(self, "_modulated") else None
        return d
