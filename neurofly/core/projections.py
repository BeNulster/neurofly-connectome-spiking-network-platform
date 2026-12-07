"""Synaptic projections between populations.

A :class:`Projection` holds a fixed set of synapses (pre index, post index,
weight) between two populations, one axonal delay, and a target input
channel on the postsynaptic population.  Weights are in mV of synaptic drive
per presynaptic spike (positive = excitatory, negative = inhibitory).

Transmission is *event driven* for spiking presynaptic populations (only the
synapses of neurons that spiked are touched) and *continuous* for graded
(non-spiking) populations.  Spikes are buffered for the axonal delay and
delivered after the threshold stage of the arrival step, which reproduces
Brian2's synaptic timing exactly.

Plastic projections keep one weight vector per batch replicate so that
independent "flies" can learn in parallel.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp

from .populations import Population

__all__ = ["Projection", "gather_rows"]


def gather_rows(indptr: np.ndarray, rows: np.ndarray):
    """Indices of all entries belonging to ``rows`` of a CSR structure.

    Returns ``(idx, counts)`` where ``idx`` concatenates
    ``range(indptr[r], indptr[r+1])`` for every r in ``rows`` (in order) and
    ``counts[k]`` is the number of entries of ``rows[k]``.
    """
    starts = indptr[rows]
    counts = indptr[rows + 1] - starts
    total = int(counts.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64), counts
    excl = np.cumsum(counts) - counts
    idx = np.repeat(starts - excl, counts) + np.arange(total, dtype=np.int64)
    return idx, counts


class Projection:
    """Synapses ``pre -> post`` with a uniform delay.

    Parameters
    ----------
    pre, post : populations.
    pre_idx, post_idx : int arrays of equal length (one entry per synapse).
    weights : float array (or scalar) in mV per spike(-equivalent).
    delay : axonal + synaptic delay in ms (rounded to whole steps).
    channel : name of the target input channel on ``post`` (default: first).
    plastic : keep per-replicate weights that plasticity rules may modify.
    name : identifier (default ``"pre->post"``).
    meta : free-form provenance / annotation dictionary.
    """

    def __init__(
        self,
        pre: Population,
        post: Population,
        pre_idx,
        post_idx,
        weights,
        delay: float = 1.8,
        channel: Optional[str] = None,
        plastic: bool = False,
        name: Optional[str] = None,
        meta: Optional[dict] = None,
    ):
        pre_idx = np.asarray(pre_idx, dtype=np.int64).ravel()
        post_idx = np.asarray(post_idx, dtype=np.int64).ravel()
        if pre_idx.shape != post_idx.shape:
            raise ValueError("pre_idx and post_idx must have the same length")
        w = np.broadcast_to(np.asarray(weights, dtype=float), pre_idx.shape).copy()
        if len(pre_idx):
            if pre_idx.min() < 0 or pre_idx.max() >= pre.n:
                raise ValueError("pre index out of range")
            if post_idx.min() < 0 or post_idx.max() >= post.n:
                raise ValueError("post index out of range")
        if delay < 0:
            raise ValueError("delay must be >= 0")
        order = np.lexsort((post_idx, pre_idx))
        self.pre, self.post = pre, post
        self.pre_idx, self.post_idx = pre_idx[order], post_idx[order]
        self.w0 = w[order]
        self.n_syn = len(self.pre_idx)
        self.delay = float(delay)
        self.channel = channel
        self.plastic = bool(plastic)
        self.name = name or f"{pre.name}->{post.name}"
        self.meta = dict(meta or {})
        self.indptr = np.zeros(pre.n + 1, dtype=np.int64)
        np.add.at(self.indptr, self.pre_idx + 1, 1)
        self.indptr = np.cumsum(self.indptr)
        # post-major view (for rules that react to postsynaptic spikes)
        self.post_order = np.argsort(self.post_idx, kind="stable")
        cnt = np.bincount(self.post_idx, minlength=post.n)
        self.post_indptr = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
        self.rules: list = []
        self.net = None

    # ------------------------------------------------------------------
    def bind(self, net) -> None:
        self.net = net
        B, dt = net.batch, net.dt
        self.B = B
        self.d = int(np.floor(self.delay / dt + 0.5))  # Brian2 SpikeQueue convention
        self.L = self.d + 1
        self.ch = self.post.channel_index(self.channel)
        dtype = net.dtype
        if self.pre.spiking:
            self.hist = np.zeros((self.L, B, self.pre.n), dtype=bool)
        else:
            if self.plastic:
                raise NotImplementedError("plasticity on graded projections is not implemented")
            self.hist = np.zeros((self.L, B, self.pre.n), dtype=dtype)
            self._W = sp.csr_matrix(
                (self.w0.astype(dtype), (self.pre_idx, self.post_idx)), shape=(self.pre.n, self.post.n)
            )
        self.w = np.tile(self.w0.astype(dtype), (B, 1)) if self.plastic else self.w0.astype(dtype).copy()
        self.gain = np.ones(B, dtype=dtype)
        self._unit_gain = True
        self.last_events = None  # (b, i, syn, b_rep) of the current step

    def set_gain(self, gain) -> None:
        """Per-replicate multiplicative gain (e.g. 0 to ablate in some replicates)."""
        g = np.broadcast_to(np.asarray(gain, dtype=self.gain.dtype), self.gain.shape)
        self.gain[:] = g
        self._unit_gain = bool(np.all(self.gain == 1.0))

    def reset_state(self) -> None:
        self.hist[:] = 0
        self.last_events = None

    def reset_weights(self) -> None:
        if self.plastic:
            self.w[:] = self.w0
        else:
            self.w[:] = self.w0

    def weight_matrix(self, batch: int = 0) -> sp.csr_matrix:
        w = self.w[batch] if self.plastic else self.w
        return sp.csr_matrix((w, (self.pre_idx, self.post_idx)), shape=(self.pre.n, self.post.n))

    # ------------------------------------------------------------------
    def transmit(self, step: int) -> None:
        slot = step % self.L
        if self.pre.spiking:
            self.hist[slot] = self.pre.spikes
        else:
            self.hist[slot] = self.pre.release
        arrived = self.hist[(step - self.d) % self.L]
        post_g = self.post.g[self.ch]
        if self.pre.spiking:
            b, i = np.nonzero(arrived)
            if b.size == 0:
                self.last_events = None
                return
            syn, counts = gather_rows(self.indptr, i)
            if syn.size == 0:
                self.last_events = (b, i, syn, np.empty(0, dtype=np.int64))
                return
            b_rep = np.repeat(b, counts)
            w = self.w[b_rep, syn] if self.plastic else self.w[syn]
            if not self._unit_gain:
                w = w * self.gain[b_rep]
            n_post = self.post.n
            contrib = np.bincount(b_rep * n_post + self.post_idx[syn], weights=w, minlength=self.B * n_post)
            contrib = contrib.reshape(self.B, n_post)
            gate = self.post.input_gate()
            if gate is not None:
                contrib *= gate
            post_g += contrib
            self.last_events = (b, i, syn, b_rep)
        else:
            if not arrived.any():
                return
            contrib = (self._W.T @ arrived.T).T * self.net.dt
            if not self._unit_gain:
                contrib = contrib * self.gain[:, None]
            gate = self.post.input_gate()
            if gate is not None:
                contrib = contrib * gate
            post_g += contrib

    def arrived_spikes(self, step: int) -> np.ndarray:
        """Presynaptic spikes arriving at the synapses at ``step`` (B, n_pre)."""
        return self.hist[(step - self.d) % self.L]

    def __repr__(self) -> str:
        return f"Projection({self.name!r}, n_syn={self.n_syn}, delay={self.delay} ms, plastic={self.plastic})"
