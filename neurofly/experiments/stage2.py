"""Stage 2 orchestration: numerosity pilot (pre-registered in docs/PREREG_stage2.md).

    neurofly stage2 calibrate      fit the VPN->KC scale (pathway A) and PN input gain (pathway B)
    neurofly stage2 run            T2.1 in all conditions + baselines + analyses (one run record)
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..numeracy import task as T
from ..storage import RunRecord

ROOT = Path(__file__).resolve().parents[2]
CAL_PATH = ROOT / "data" / "calibration" / "stage2_calibration.json"

# Seeds (pre-registered; never used elsewhere)
FRONTEND_SEED = 81001          # normalisation images 81001; VPN RFs 81002; PN-type RFs 81003
CALIBRATION_SEED = 82001       # calibration images
PLAN_SEED = 83001              # T2.1 stimulus plan, network noise, label shuffles
BASELINE_SEED = 84001          # training-distribution images for the confound model and data-rich baselines


def calibrate(root=None) -> RunRecord:
    sel = T.select_visual_readout()
    rec = RunRecord("stage2_calibration", {"frontend_seed": FRONTEND_SEED, "calibration_seed": CALIBRATION_SEED,
                                           "target_fraction": 0.075, "readout": sel["mbon_type"]}, root=root)
    rec.log(f"readout {sel['mbon_type']}, reinforcement {sel['dan_types']}")
    fe = T.build_frontend(140, 84, FRONTEND_SEED)
    cal = T.calibrate_stage2(fe, sel["mbon_type"], CALIBRATION_SEED, out=rec.log)
    CAL_PATH.write_text(json.dumps(asdict(cal), indent=2))
    rec.save_json("metrics.json", {"calibration": asdict(cal), "readout_selection": sel,
                                   "t22_compartments": T.compartment_candidates(), "frontend": fe.describe()})
    rec.log(json.dumps(asdict(cal)))
    rec.finalize()
    return rec


def load_calibration() -> T.Stage2Calibration:
    return T.Stage2Calibration(**json.loads(CAL_PATH.read_text()))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="neurofly stage2")
    ap.add_argument("what", choices=["calibrate", "run"])
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    if a.what == "calibrate":
        print(calibrate().dir)
    else:
        print(run(workers=a.workers).dir)


if __name__ == "__main__":
    main()
