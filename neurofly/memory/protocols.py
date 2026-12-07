"""Trial machinery shared by memory experiments on the mushroom-body circuit.

A *trial* is a list of :class:`Segment` objects run back-to-back after the
fast network state has been reset (inter-trial interval long compared with
all membrane, synaptic, trace and dopamine time constants).  Each segment
fixes the PN input (odor) and the DAN drive for every replicate in the batch.
Spike counts are accumulated over the segments flagged ``record``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..core import SpikeCounter

__all__ = ["Segment", "TrialRunner"]


@dataclass
class Segment:
    duration: float                       # ms
    odor: Optional[np.ndarray] = None     # (B, n_types) activations, None = spontaneous
    dan_rates: Optional[np.ndarray] = None  # (B, n_DAN) Hz, None = silent
    record: bool = False
    vpn_rates: Optional[np.ndarray] = None  # (B, n_VPN) Hz, None = baseline (only if the circuit has VPNs)
    label: str = ""


class TrialRunner:
    """Runs trials on a :class:`~neurofly.biodata.mushroom_body.MushroomBody`."""

    def __init__(self, mb, settle_ms: float = 50.0):
        self.mb = mb
        self.settle_ms = float(settle_ms)
        self.kc_counter = mb.net.add(SpikeCounter(mb.kc))
        self.mbon_counter = mb.net.add(SpikeCounter(mb.mbon))
        self.n_trials = 0

    def run(self, segments: list[Segment], label: Optional[str] = None) -> dict:
        mb, net = self.mb, self.mb.net
        net.reset_dynamics()
        mb.set_odor(None)
        mb.dan.set_rates(0.0)
        if getattr(mb, "vpn", None) is not None:
            mb.set_vpn(None)
        net.run(self.settle_ms)
        kc = np.zeros((net.batch, mb.kc.n), dtype=np.int64)
        mbon = np.zeros((net.batch, mb.mbon.n), dtype=np.int64)
        rec_ms = 0.0
        for seg in segments:
            mb.set_odor(seg.odor)
            mb.dan.set_rates(0.0 if seg.dan_rates is None else seg.dan_rates)
            if getattr(mb, "vpn", None) is not None:
                mb.set_vpn(seg.vpn_rates)
            elif seg.vpn_rates is not None:
                raise ValueError("segment has VPN rates but the circuit has no VPNs")
            self.kc_counter.reset()
            self.mbon_counter.reset()
            net.run(seg.duration)
            if seg.record:
                kc += self.kc_counter.counts
                mbon += self.mbon_counter.counts
                rec_ms += seg.duration
        if label is not None:
            net.flush_learning_log(label, net.t - sum(s.duration for s in segments), net.t)
        self.n_trials += 1
        return {"kc": kc, "mbon": mbon, "record_ms": rec_ms}

    # -------------------------------------------------- common trial types
    def test(self, odor, duration: float = 300.0, label: Optional[str] = None) -> dict:
        """Present an odor without reinforcement and record responses."""
        return self.run([Segment(duration, odor, None, record=True)], label=label)

    def dan_rates(self, cell_types, rate_hz: float, batch_mask=None) -> np.ndarray:
        mb = self.mb
        r = np.zeros((mb.net.batch, mb.dan.n))
        r[:, mb.dan_index(cell_types)] = rate_hz
        if batch_mask is not None:
            r *= np.asarray(batch_mask, float)[:, None]
        return r
