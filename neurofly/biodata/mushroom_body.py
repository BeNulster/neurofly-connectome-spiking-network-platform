"""Connectome-grounded mushroom body (MB) circuit.

Builds a spiking model of one hemisphere's mushroom body from the FlyWire
subset produced by :mod:`neurofly.biodata.flywire`:

    PN (Poisson, stimulus-driven) --connectome--> KC (LIF) --connectome--> MBON (LIF)
                                                   ^   |
                                  APL (graded) ----'   '----> APL
    DAN (Poisson, reinforcement) --(dopamine, compartment map from DAN->MBON synapses)--> KC->MBON plasticity

Every synapse present in the model exists in the connectome, with weight
``n_synapses x w_syn x scale`` (w_syn = 0.275 mV, Shiu et al. 2024).  Scale
factors other than 1 are calibrations and are recorded in the provenance
ledger together with their target.  Components that are not biological data
(stimuli, reinforcement schedules, the dopamine rule's time constants) are
labelled as assumptions or artificial.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ..core import GradedParams, GradedPopulation, LIFParams, LIFPopulation, Network, PoissonPopulation
from ..plasticity import DopamineSTDP, Neuromodulator
from ..sensory import RateEncoder
from .flywire import MBConnectome, default_dataset_path
from .parameters import LIF as LIF_PARAMS
from .provenance import ProvenanceLedger
from .shuffle import degree_preserving_shuffle

__all__ = ["MBConfig", "MushroomBody"]


@dataclass(frozen=True)
class MBConfig:
    dataset: Optional[str] = None
    kc_types: Optional[tuple] = None          # None = all KC types
    mbon_types: Optional[tuple] = None        # None = all MBONs in the dataset
    min_mbon_kc_synapses: int = 200           # MBONs with fewer synapses from these KCs are dropped
    kc_class_gain: tuple = ()                 # ((cell_type_prefix, gain), ...) on PN->KC weights (calibrated)
    include_kc_kc: bool = False
    w_syn: float = 0.275
    scale_pn_kc: float = 1.0
    scale_kc_apl: float = 1.0
    scale_apl_kc: float = 1.0
    scale_kc_mbon: float = 1.0
    scale_kc_kc: float = 1.0
    delay: float = 1.8
    lif: LIFParams = LIFParams()
    apl: GradedParams = GradedParams(gain=0.02, r_max=1.0)
    pn_baseline_hz: float = 5.0
    pn_max_hz: float = 100.0
    plastic: bool = True
    da_tau: float = 300.0
    kc_trace_tau: float = 300.0
    A_dep: float = 0.02
    A_pot: float = 0.005
    w_max_factor: float = 2.0
    recovery_tau: Optional[float] = None
    dt: float = 0.1
    batch: int = 1
    seed: int = 0
    calibration_note: str = ""
    pn_kc_shuffle_seed: Optional[int] = None  # degree-preserving shuffle of PN->KC partners (wiring control)
    include_vpn: bool = False                 # visual projection neurons (Poisson) -> KC, from the connectome
    scale_vpn_kc: float = 1.0                 # calibrated (Stage 2): visual KC response sparseness
    vpn_baseline_hz: float = 5.0              # assumption (same as PN baseline)
    vpn_max_hz: float = 150.0                 # assumption (same as PN peak)


class MushroomBody:
    """A runnable MB circuit with handles to its populations and provenance."""

    def __init__(self, cfg: MBConfig = MBConfig(), connectome: Optional[MBConnectome] = None):
        self.cfg = cfg
        self.cx = connectome or MBConnectome.load(cfg.dataset or default_dataset_path())
        cx, c = self.cx, cfg
        self.ledger = ProvenanceLedger()
        L = self.ledger

        kc_tab = cx.population("KC", c.kc_types)
        pn_tab = cx.population("PN")
        mbon_tab = cx.population("MBON", c.mbon_types)
        if c.min_mbon_kc_synapses > 0:
            # keep MBONs that are substantial outputs of these KCs, whatever their soma side (several
            # MBON types, e.g. MBON01-06 and MBON09, have their cell bodies contralateral to their dendrites)
            _, mj, ns, _ = cx.edges_between(kc_tab, mbon_tab)
            kc_in = np.bincount(mj, weights=ns, minlength=len(mbon_tab))
            mbon_tab = mbon_tab[kc_in >= c.min_mbon_kc_synapses].reset_index(drop=True)
        dan_tab = cx.population("DAN")
        apl_tab = cx.population("APL")
        if c.mbon_types is not None:
            missing = set(c.mbon_types) - set(mbon_tab.cell_type)
            if missing:
                raise ValueError(f"MBON types not in dataset: {sorted(missing)}")
        self.tables = {"PN": pn_tab, "KC": kc_tab, "MBON": mbon_tab, "DAN": dan_tab, "APL": apl_tab}

        net = Network(dt=c.dt, batch=c.batch, seed=c.seed, name="mushroom_body")
        self.net = net
        self.pn = net.add(PoissonPopulation("PN", len(pn_tab), rate=c.pn_baseline_hz))
        self.kc = net.add(LIFPopulation("KC", len(kc_tab), c.lif))
        self.apl = net.add(GradedPopulation("APL", 1, c.apl))
        self.mbon = net.add(LIFPopulation("MBON", len(mbon_tab), c.lif))
        self.dan = net.add(PoissonPopulation("DAN", len(dan_tab), rate=0.0))
        self.vpn = None
        if c.include_vpn:
            vpn_tab = cx.population("VPN")
            self.tables["VPN"] = vpn_tab
            self.vpn = net.add(PoissonPopulation("VPN", len(vpn_tab), rate=c.vpn_baseline_hz))
        src = f"FlyWire 783 ({cx.provenance['sources']['connectivity']['repo']}); annotations " \
              f"{cx.provenance['sources']['annotations']['repo']}"
        L.add("Neuron identities and counts", "connectome", src,
              f"{len(pn_tab)} PN, {len(kc_tab)} KC, 1 APL, {len(mbon_tab)} MBON, {len(dan_tab)} DAN "
              f"(side {cx.summary['side']})")
        L.add("LIF neuron model (KC, MBON)", "literature", "Shiu2024; KakariaDeBivort2017",
              "current-based LIF; v_rest -52, v_th -45 mV, tau_m 20 ms, t_ref 2.2 ms, tau_syn 5 ms",
              params={k: v.value for k, v in LIF_PARAMS.items()})
        L.add("APL as non-spiking graded neuron", "measured", "Amin2020; Papadopoulou2011",
              f"release gain {c.apl.gain}/ms/mV, r_max {c.apl.r_max}/ms (gain: calibrated/assumed)")
        self.proj = {}

        def add_proj(name, pre_pop, post_pop, pre_tab, post_tab, scale, sign_override=None, plastic=False,
                     note="", post_gain=None, shuffle_seed=None):
            i, j, nsyn, sign = cx.edges_between(pre_tab, post_tab)
            if shuffle_seed is not None:
                i, j, nsyn, sign = degree_preserving_shuffle(i, j, nsyn, sign, len(pre_tab), shuffle_seed)
                L.add(f"{name} partners shuffled (wiring control)", "artificial", "",
                      f"degree-preserving shuffle, seed {shuffle_seed}: each postsynaptic neuron keeps its synapse "
                      "counts; presynaptic partners redrawn uniformly without replacement")
            if sign_override is not None:
                sign = np.full_like(sign, float(sign_override))
            w = nsyn * c.w_syn * scale * sign
            if post_gain is not None:
                w = w * post_gain[j]
            pr = net.connect(pre_pop, post_pop, i, j, np.abs(w) if plastic else w, delay=c.delay,
                             plastic=plastic, name=name,
                             meta={"n_synapses_total": int(nsyn.sum()), "scale": scale})
            self.proj[name] = pr
            kind = "connectome" if scale == 1.0 else "calibrated"
            L.add(f"{name} connectivity", "connectome", src,
                  f"{len(i)} connections, {int(nsyn.sum())} synapses")
            L.add(f"{name} weight", kind if scale != 1.0 else "literature",
                  "Shiu2024 (w_syn)" + ("; scale calibrated" if scale != 1.0 else ""),
                  f"w = n_syn x {c.w_syn} mV x {scale:g}" + (f"; {note}" if note else ""))
            return pr

        kc_gain = np.ones(len(kc_tab))
        for prefix, gain in c.kc_class_gain:
            kc_gain[kc_tab.cell_type.str.startswith(prefix).values] = gain
        self.kc_gain = kc_gain
        add_proj("PN->KC", self.pn, self.kc, pn_tab, kc_tab, c.scale_pn_kc, post_gain=kc_gain,
                 shuffle_seed=c.pn_kc_shuffle_seed)
        if c.kc_class_gain:
            L.add("KC-class-specific PN->KC gain", "calibrated", "assumption: comparable response sparseness across "
                  "KC classes", ", ".join(f"{p}: x{g:.3f}" for p, g in c.kc_class_gain) +
                  "; connectome PN->KC synapse counts alone leave these KCs nearly silent under homogeneous LIF "
                  "parameters")
        add_proj("KC->APL", self.kc, self.apl, kc_tab, apl_tab, c.scale_kc_apl, sign_override=+1,
                 note="KCs are cholinergic (Barnstedt2016)")
        add_proj("APL->KC", self.apl, self.kc, apl_tab, kc_tab, c.scale_apl_kc, sign_override=-1,
                 note="APL is GABAergic; graded transmission")
        add_proj("KC->MBON", self.kc, self.mbon, kc_tab, mbon_tab, c.scale_kc_mbon, sign_override=+1,
                 plastic=c.plastic, note="KCs are cholinergic (Barnstedt2016)")
        if c.include_vpn:
            add_proj("VPN->KC", self.vpn, self.kc, self.tables["VPN"], kc_tab, c.scale_vpn_kc,
                     note="signs from the connectome transmitter prediction")
            L.add("VPN population", "connectome", src,
                  f"{len(self.tables['VPN'])} visual projection neurons presynaptic to these KCs (mainly onto "
                  "KCg-d and KCab-p); Poisson sources driven by an artificial image front end")
        if c.include_kc_kc:
            add_proj("KC->KC", self.kc, self.kc, kc_tab, kc_tab, c.scale_kc_kc, sign_override=+1,
                     note="functional sign uncertain; included as excitatory by explicit choice")
        else:
            L.add("KC->KC axo-axonal synapses", "assumption", "Li2020",
                  "excluded (functional sign not established)")
        L.add("Other inputs to KCs/MBONs (" + ("" if c.include_vpn else "VPN, ") +
              "MBON->MBON, DAN->KC ionotropic, ...)", "assumption", "", "not modelled in this circuit")

        # ---------------------------------------------- dopamine compartments
        di, mj, nsyn, _ = cx.edges_between(dan_tab, mbon_tab)
        M = np.zeros((len(dan_tab), len(mbon_tab)))
        np.add.at(M, (di, mj), nsyn)
        col = M.sum(axis=0)
        has_da = col > 0
        M[:, has_da] /= col[has_da]
        self.da_mapping = M
        self.da = net.add(Neuromodulator("dopamine", self.dan, M, tau=c.da_tau,
                                         compartment_names=list(mbon_tab.cell_type)))
        L.add("Dopamine compartments", "connectome", src,
              "each MBON's compartment receives dopamine from DANs in proportion to DAN->MBON synapse counts")
        self.rule = None
        if c.plastic:
            pr = self.proj["KC->MBON"]
            syn_comp = np.where(has_da[pr.post_idx], pr.post_idx, -1)
            self.rule = net.add(DopamineSTDP(pr, self.da, syn_comp, tau_pre=c.kc_trace_tau, A_dep=c.A_dep,
                                             A_pot=c.A_pot, w_max_factor=c.w_max_factor,
                                             recovery_tau=c.recovery_tau))
            L.add("KC->MBON dopamine-timing plasticity (sign/order)", "measured", "Hige2015; Handler2019",
                  "KC-before-dopamine depresses, dopamine-before-KC potentiates")
            L.add("Plasticity time constants and amplitudes", "assumption", "",
                  f"tau_KC {c.kc_trace_tau} ms, tau_DA {c.da_tau} ms, A_dep {c.A_dep}, A_pot {c.A_pot}, "
                  f"w_max {c.w_max_factor} x w0, recovery_tau {c.recovery_tau}")

        # ------------------------------------------------- stimulus encoding
        self.pn_types = sorted(pn_tab.cell_type.unique())
        type_ix = {t: k for k, t in enumerate(self.pn_types)}
        self.encoder = RateEncoder(pn_tab.cell_type.map(type_ix).values, c.pn_baseline_hz, c.pn_max_hz)
        L.add("Odor stimuli -> PN rates", "artificial", "",
              f"synthetic activation per PN type ({len(self.pn_types)} types); rate = "
              f"{c.pn_baseline_hz} + ({c.pn_max_hz} - {c.pn_baseline_hz}) x activation Hz")
        if c.calibration_note:
            L.add("Calibration", "calibrated", "Lin2014; Honegger2011", c.calibration_note)
        net.build()

    # ------------------------------------------------------------ helpers
    @property
    def n_pn_types(self) -> int:
        return len(self.pn_types)

    def set_odor(self, activation) -> None:
        """activation: (n_types,) or (batch, n_types) in [0, 1]; None = spontaneous only."""
        if activation is None:
            self.pn.set_rates(self.cfg.pn_baseline_hz)
            return
        a = np.asarray(activation, dtype=float)
        if a.ndim == 1:
            a = np.broadcast_to(a, (self.net.batch, a.size))
        self.pn.set_rates(self.encoder.rates(a))

    def set_vpn(self, rates) -> None:
        """VPN rates in Hz, (n_vpn,) or (batch, n_vpn); None = baseline."""
        if self.vpn is None:
            if rates is not None:
                raise ValueError("this circuit was built without VPNs (MBConfig.include_vpn=False)")
            return
        if rates is None:
            self.vpn.set_rates(self.cfg.vpn_baseline_hz)
            return
        r = np.asarray(rates, dtype=float)
        if r.ndim == 1:
            r = np.broadcast_to(r, (self.net.batch, r.size))
        self.vpn.set_rates(r)

    def dan_index(self, cell_types: Sequence[str]) -> np.ndarray:
        t = self.tables["DAN"]
        return np.flatnonzero(t.cell_type.isin(list(cell_types)).values)

    def mbon_index(self, cell_types: Sequence[str]) -> np.ndarray:
        t = self.tables["MBON"]
        return np.flatnonzero(t.cell_type.isin(list(cell_types)).values)

    def set_dan(self, cell_types: Sequence[str] = (), rate_hz: float = 0.0, batch_mask=None) -> None:
        """Drive the named DAN types at ``rate_hz`` (others silent); optional per-replicate mask."""
        r = np.zeros((self.net.batch, self.dan.n))
        if len(cell_types):
            r[:, self.dan_index(cell_types)] = rate_hz
        if batch_mask is not None:
            r *= np.asarray(batch_mask, float)[:, None]
        self.dan.set_rates(r)

    def describe(self) -> dict:
        return {"config": {k: (v if isinstance(v, (int, float, str, bool, type(None), tuple)) else repr(v))
                           for k, v in vars(self.cfg).items()},
                "network": self.net.summary(), "provenance": self.ledger.as_list(),
                "dataset_provenance": self.cx.provenance}
