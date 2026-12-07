"""Parameter table with provenance.

Values that come from the literature are copied from primary sources (for the
LIF constants, from ``model.py`` of the Shiu et al. 2024 repository, which
itself cites the original sources).  Everything NEUROFLY chose itself is tagged
``assumption`` or ``calibrated``.
"""
from __future__ import annotations

from .provenance import Param

LIF = {
    "v_rest": Param(-52.0, "mV", "literature", "KakariaDeBivort2017 via Shiu2024"),
    "v_reset": Param(-52.0, "mV", "literature", "KakariaDeBivort2017 via Shiu2024"),
    "v_th": Param(-45.0, "mV", "literature", "KakariaDeBivort2017 via Shiu2024"),
    "tau_m": Param(20.0, "ms", "literature", "KakariaDeBivort2017 via Shiu2024", "C*R = 0.002 uF * 10 MOhm"),
    "tau_syn": Param(5.0, "ms", "literature", "Jurgensen2021 via Shiu2024"),
    "t_ref": Param(2.2, "ms", "literature", "Lazar2021 via Shiu2024"),
    "delay": Param(1.8, "ms", "literature", "Paul2015 via Shiu2024"),
    "w_syn": Param(0.275, "mV/synapse", "literature", "Shiu2024",
                   "free parameter of the whole-brain model; weight = n_synapses x w_syn x sign"),
}

MUSHROOM_BODY_OBSERVATIONS = {
    "kc_response_fraction": Param((0.05, 0.10), "fraction", "measured", "Lin2014; Honegger2011",
                                  "~5-10% of Kenyon cells respond to a given odor"),
    "kc_claws_light_microscopy": Param(7.0, "claws/KC", "measured", "Caron2013", "range 2-11, n=200"),
    "kc_claws_em": Param((5.2, 1.6), "claws/KC (mean, sd)", "measured", "Zheng2022"),
    "apl_non_spiking": Param(True, "", "measured", "Amin2020; Papadopoulou2011"),
    "apl_controls_sparseness": Param(True, "", "measured", "Lin2014",
                                     "blocking APL feedback reduces sparseness, raises inter-odor correlation, "
                                     "impairs discrimination of similar (not dissimilar) odors"),
    "kc_neurotransmitter": Param("acetylcholine", "", "measured", "Barnstedt2016",
                                 "FlyWire's predicted top_nt for KCs is 'dopamine' (Eckstein2024 classifier); "
                                 "NEUROFLY uses the experimentally established identity"),
    "forward_pairing_depresses": Param(True, "", "measured", "Hige2015; Handler2019"),
    "backward_pairing_potentiates": Param(True, "", "measured", "Handler2019"),
    "novelty_suppression_alpha_prime_3": Param(True, "", "measured", "Hattori2017",
                                               "repeated odor exposure suppresses MBON-a'3 responses via dopamine"),
}

MODEL_ASSUMPTIONS = {
    "pn_baseline_rate": Param(5.0, "Hz", "assumption", "", "spontaneous PN firing; order of magnitude only"),
    "pn_max_rate": Param(100.0, "Hz", "assumption", "", "peak odor-evoked PN firing in the synthetic odor model"),
    "da_tau": Param(300.0, "ms", "assumption", "", "dopamine level decay; compressed relative to behavioural time scales"),
    "kc_trace_tau": Param(300.0, "ms", "assumption", "", "KC eligibility trace for dopamine plasticity"),
    "kc_kc_excluded": Param(True, "", "assumption", "Li2020",
                            "KC->KC axo-axonal synapses are numerous but their functional sign is not established; "
                            "excluded by default (switchable)"),
    "dan_as_modulatory_only": Param(True, "", "assumption", "Aso2014a",
                                    "DAN->KC/MBON synapses act only through the dopamine plasticity signal"),
}
