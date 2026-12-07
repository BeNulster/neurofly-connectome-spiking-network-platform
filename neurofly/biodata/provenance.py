"""Provenance tracking: every parameter and circuit component carries its origin.

NEUROFLY keeps a hard distinction between what was *measured* in flies and
what was *chosen* by the modeller.  Each value is tagged with one of:

``connectome``   counted from an electron-microscopy connectome (e.g. synapse counts)
``measured``     an experimental measurement reported in the literature
``literature``   a modelling value taken from a published model
``calibrated``   fitted by NEUROFLY to reproduce a published observation
                 (the target and its source are recorded)
``assumption``   chosen by the modeller; no direct biological support claimed
``artificial``   an experimental device with no biological counterpart
                 (synthetic stimuli, decoders, task protocols)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

KINDS = ("connectome", "measured", "literature", "calibrated", "assumption", "artificial")


@dataclass(frozen=True)
class Param:
    value: Any
    unit: str
    kind: str
    source: str
    note: str = ""

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown provenance kind {self.kind!r}; use one of {KINDS}")

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Component:
    """A circuit component (population, projection, stimulus, readout...)."""

    name: str
    kind: str
    source: str
    note: str = ""
    details: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown provenance kind {self.kind!r}; use one of {KINDS}")

    def as_dict(self) -> dict:
        return asdict(self)


class ProvenanceLedger:
    """Ordered collection of components, rendered into every run record and report."""

    def __init__(self):
        self.items: list[Component] = []

    def add(self, name: str, kind: str, source: str, note: str = "", **details) -> Component:
        c = Component(name, kind, source, note, details)
        self.items.append(c)
        return c

    def as_list(self) -> list[dict]:
        return [c.as_dict() for c in self.items]

    def table_markdown(self) -> str:
        rows = ["| Component | Provenance | Source | Note |", "|---|---|---|---|"]
        for c in self.items:
            rows.append(f"| {c.name} | {c.kind} | {c.source} | {c.note} |")
        return "\n".join(rows)
