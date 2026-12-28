"""Synaptic learning engine (subsystem 3 of 10)."""
from .modulators import Neuromodulator
from .rules import STDP, DopamineSTDP, HebbianCoincidence, PlasticityRule

__all__ = ["Neuromodulator", "PlasticityRule", "STDP", "HebbianCoincidence", "DopamineSTDP"]
