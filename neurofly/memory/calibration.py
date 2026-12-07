"""Calibration of the mushroom-body circuit against published observations.

Only two quantities are calibrated, and both are recorded with their target:

1. **APL feedback gain** -> fraction of KCs responding to an odor with APL
   intact = ``target_kc_fraction`` (measured range 5-10%: Lin et al. 2014;
   Honegger et al. 2011).  "Responding" = at least one spike during a 300 ms
   odor presentation.
2. **KC->MBON weight scale** -> median odor response of the readout MBONs =
   ``target_mbon_hz``.  This is an *assumption-level* calibration that places
   MBONs in a responsive range (unmodelled excitatory inputs to MBONs are
   missing from the circuit); no claim about absolute MBON rates is made.

Calibration uses its own odors (seed offset) that are never used in the
experiments.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..biodata.mushroom_body import MBConfig, MushroomBody
from ..core import GradedParams, SpikeCounter
from ..sensory import OdorSpace


# Olfactory KC classes.  gamma-main and alpha/beta-core/surface KCs are matched by *exact* type name:
# a prefix match on "KCab" would also capture the 61 visual alpha/beta-posterior KCs ("KCab-p"),
# which receive no PN input (bug in v0.1, fixed in v0.2).  alpha'/beta' KCs are matched by prefix
# (KCapbp-m, KCapbp-ap1, KCapbp-ap2 and the single "KCa'b'-ap1").
OLFACTORY_KC_TYPES = ("KCg-m", "KCab")
APB_PREFIXES = ("KCapbp", "KCa'b'")
VISUAL_KC_TYPES = ("KCg-d", "KCab-p")   # receive visual projection-neuron input (Vogt 2016; Li 2020)


def olfactory_kc_mask(cell_types) -> np.ndarray:
    """Boolean mask of olfactory Kenyon cells (exact gamma-m/alpha-beta types plus alpha'/beta' prefixes)."""
    ct = pd.Series(np.asarray(cell_types, dtype=object)).astype(str)
    return (ct.isin(OLFACTORY_KC_TYPES) | ct.str.startswith(APB_PREFIXES)).values


def apb_kc_mask(cell_types) -> np.ndarray:
    ct = pd.Series(np.asarray(cell_types, dtype=object)).astype(str)
    return ct.str.startswith(APB_PREFIXES).values


def visual_kc_mask(cell_types) -> np.ndarray:
    ct = pd.Series(np.asarray(cell_types, dtype=object)).astype(str)
    return ct.isin(VISUAL_KC_TYPES).values


@dataclass
class MBCalibration:
    apl_gain: float
    apb_gain: float
    scale_kc_mbon: float
    pn_max_hz: float
    target_kc_fraction: float
    achieved_kc_fraction: float
    achieved_kc_fraction_no_apl: float
    achieved_fraction_by_class: dict
    target_mbon_hz: float
    achieved_mbon_hz: float
    achieved_mbon_hz_by_type: dict
    readout_mbons: tuple
    n_odors: int
    seed: int

    def kc_class_gain(self) -> tuple:
        return tuple((p, self.apb_gain) for p in APB_PREFIXES)

    def apply(self, cfg: MBConfig) -> MBConfig:
        note = (f"APL gain {self.apl_gain:.5f} -> {self.achieved_kc_fraction:.3f} of olfactory KCs respond "
                f"(target {self.target_kc_fraction}; {self.achieved_kc_fraction_no_apl:.3f} with APL blocked); "
                f"a'b' KC PN-input gain x{self.apb_gain:.2f} (equalises class response fractions); "
                f"KC->MBON scale {self.scale_kc_mbon:.3f} -> median readout MBON response "
                f"{self.achieved_mbon_hz:.1f} Hz (target {self.target_mbon_hz}, assumption)")
        return replace(cfg, apl=replace(cfg.apl, gain=self.apl_gain), scale_kc_mbon=self.scale_kc_mbon,
                       pn_max_hz=self.pn_max_hz, kc_class_gain=self.kc_class_gain(), calibration_note=note)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path) -> "MBCalibration":
        d = json.loads(Path(path).read_text())
        d["readout_mbons"] = tuple(d["readout_mbons"])
        return cls(**d)


def _measure(base: MBConfig, apl_gain: float, scale_kc_mbon: float, apb_gain: float, odors: np.ndarray,
             apl_on: bool = True, readout=("MBON11",)) -> dict:
    cfg = replace(base, apl=replace(base.apl, gain=apl_gain), scale_kc_mbon=scale_kc_mbon,
                  kc_class_gain=tuple((p, apb_gain) for p in APB_PREFIXES), batch=len(odors), plastic=False)
    mb = MushroomBody(cfg)
    if not apl_on:
        mb.proj["APL->KC"].set_gain(0.0)
    kc_c = mb.net.add(SpikeCounter(mb.kc))
    mb_c = mb.net.add(SpikeCounter(mb.mbon))
    mb.set_odor(None)
    mb.net.run(50.0)
    mb.set_odor(odors)
    kc_c.reset()
    mb_c.reset()
    mb.net.run(300.0)
    resp = kc_c.counts > 0
    kt = mb.tables["KC"].cell_type
    olf = olfactory_kc_mask(kt)
    apb = apb_kc_mask(kt)
    gab = kt.isin(OLFACTORY_KC_TYPES).values
    by_class = {k: float(resp[:, (kt == k).values].mean()) for k in sorted(kt.unique()) if (kt == k).sum() >= 10}
    rates = {}
    for m in readout:
        ix = mb.mbon_index([m])
        rates[m] = float(np.median(mb_c.counts[:, ix] / 0.3))
    return {"olf": float(resp[:, olf].mean()), "apb": float(resp[:, apb].mean()),
            "gab": float(resp[:, gab].mean()), "by_class": by_class,
            "readout_median": float(np.median([mb_c.counts[:, mb.mbon_index([m])] / 0.3 for m in readout])),
            "readout_by_type": rates}


def _bisect(fn, target, lo, hi, increasing, iters=14, tol=0.002, log=True, verbose=False, name="", out=print):
    mid = None
    for _ in range(iters):
        mid = float(np.sqrt(lo * hi)) if log else 0.5 * (lo + hi)
        val = fn(mid)
        if verbose:
            out(f"    {name} {mid:.5f} -> {val:.4f} (target {target:.4f})")
        if abs(val - target) < tol:
            break
        if (val < target) == increasing:
            lo = mid
        else:
            hi = mid
    return mid


def calibrate(base: MBConfig = MBConfig(), target_kc_fraction: float = 0.075, target_mbon_hz: float = 30.0,
              pn_max_hz: float = 150.0, readout_mbons=("MBON11", "MBON16", "MBON17"), n_odors: int = 24,
              seed: int = 12345, outer_iterations: int = 3, verbose: bool = True, out=print) -> MBCalibration:
    base = replace(base, pn_max_hz=pn_max_hz, seed=seed)
    probe = MushroomBody(replace(base, batch=1, plastic=False))
    odors = OdorSpace(probe.n_pn_types).random(np.random.default_rng(seed), n_odors)
    apl_gain, apb_gain = 0.0035, 1.0
    for outer in range(outer_iterations):
        if verbose:
            out(f"  outer iteration {outer + 1}")
        apl_gain = _bisect(lambda g: _measure(base, g, 1.0, apb_gain, odors)["olf"], target_kc_fraction,
                           1e-4, 0.1, increasing=False, verbose=verbose, name="APL gain", out=out)
        m = _measure(base, apl_gain, 1.0, apb_gain, odors)
        apb_gain = _bisect(lambda g: _measure(base, apl_gain, 1.0, g, odors)["apb"], m["gab"],
                           0.5, 8.0, increasing=True, verbose=verbose, name="a'b' gain", out=out)
    final = _measure(base, apl_gain, 1.0, apb_gain, odors)
    no_apl = _measure(base, apl_gain, 1.0, apb_gain, odors, apl_on=False)
    scale = _bisect(lambda s: _measure(base, apl_gain, s, apb_gain, odors, readout=readout_mbons)["readout_median"],
                    target_mbon_hz, 0.25, 16.0, increasing=True, tol=1.0, verbose=verbose, name="KC->MBON scale",
                    out=out)
    r = _measure(base, apl_gain, scale, apb_gain, odors, readout=readout_mbons)
    return MBCalibration(apl_gain=apl_gain, apb_gain=apb_gain, scale_kc_mbon=scale, pn_max_hz=pn_max_hz,
                         target_kc_fraction=target_kc_fraction, achieved_kc_fraction=final["olf"],
                         achieved_kc_fraction_no_apl=no_apl["olf"], achieved_fraction_by_class=final["by_class"],
                         target_mbon_hz=target_mbon_hz, achieved_mbon_hz=r["readout_median"],
                         achieved_mbon_hz_by_type=r["readout_by_type"], readout_mbons=tuple(readout_mbons),
                         n_odors=n_odors, seed=seed)


def default_calibration_path() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "calibration" / "mb_calibration.json"
