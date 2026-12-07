"""Sensory input processing (subsystem 5 of 10)."""
from .encoders import RateEncoder
from .odors import OdorSpace, cosine_similarity

__all__ = ["RateEncoder", "OdorSpace", "cosine_similarity"]
