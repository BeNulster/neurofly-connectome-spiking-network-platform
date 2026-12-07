"""Generate the interactive 3D viewer from a simulated odor-dopamine pairing trial."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..biodata.mushroom_body import MushroomBody
from ..core import SpikeMonitor
from ..memory.experiments import calibrated_config
from ..sensory import OdorSpace
from ..viz.anatomy3d import build_viewer


def make_viewer(out: str | Path, seed: int = 1) -> Path:
    mb = MushroomBody(calibrated_config(batch=1, seed=seed))
    mons = {p: mb.net.add(SpikeMonitor(getattr(mb, p.lower()))) for p in ("PN", "KC", "MBON", "DAN")}
    odor = OdorSpace(mb.n_pn_types).random(np.random.default_rng(seed))
    mb.set_odor(None)
    mb.net.run(100.0)
    mb.set_odor(odor)
    mb.net.run(200.0)
    mb.set_dan(["PPL101"], 30.0)
    mb.net.run(300.0)
    mb.set_odor(None)
    mb.set_dan([], 0.0)
    mb.net.run(200.0)
    neurons = mb.cx.neurons.copy()
    # rows of each population in the viewer must follow the model's order
    tabs = {p: mb.tables[p] for p in ("PN", "KC", "APL", "MBON", "DAN")}
    import pandas as pd
    ordered = pd.concat([neurons.set_index("root_id").loc[t.root_id].reset_index().assign(population=p)
                         for p, t in tabs.items()])
    spikes = {p: (m.t, m.i) for p, m in mons.items()}
    bin_ms = 5.0
    events = {int(100 / bin_ms): "odor on", int(300 / bin_ms): "dopamine on (PPL1-γ1pedc)",
              int(600 / bin_ms): "odor and dopamine off"}
    return build_viewer(
        ordered, spikes, 800.0, out, bin_ms=bin_ms,
        title="NEUROFLY · mushroom body in 3D",
        subtitle=(f"{len(ordered):,} neurons of the right mushroom body at their FlyWire soma positions "
                  "(release 783). Playback: one simulated odor presentation paired with dopamine."),
        note=("Positions are real (FlyWire, CC BY-NC 4.0; cite Dorkenwald et al. 2024, Schlegel et al. 2024). "
              "Activity is simulated by NEUROFLY v0.1 with connectome synapse counts; the odor is synthetic. "
              "Drag to rotate, scroll or pinch to zoom, tap a population to hide it."),
        events=events)
