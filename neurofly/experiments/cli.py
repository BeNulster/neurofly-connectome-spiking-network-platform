"""Command-line interface.

    neurofly validate            Stage 0: engine validation (needs brian2 for the cross-check)
    neurofly calibrate           re-fit the two calibrated circuit quantities
    neurofly stage1 [--quick]    Stage 1 memory experiments
    neurofly phase2 r1|r2|grid|wiring   v0.2 replications (R1, R2) and exploratory checks
    neurofly stage2 calibrate|run       Stage 2 numerosity pilot
    neurofly viewer OUT.html     interactive 3D anatomy + activity viewer
    neurofly runs                list run records
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="neurofly", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--no-brian2", action="store_true")
    sub.add_parser("calibrate")
    s1 = sub.add_parser("stage1")
    s1.add_argument("--quick", action="store_true")
    p2 = sub.add_parser("phase2", help="R1/R2 confirmatory replications; exploratory grid/wiring control")
    p2.add_argument("what", choices=["r1", "r2", "grid", "wiring"])
    p2.add_argument("--workers", type=int, default=None)
    s2 = sub.add_parser("stage2", help="numerosity pilot: calibrate | run")
    s2.add_argument("what", choices=["calibrate", "run"])
    s2.add_argument("--workers", type=int, default=None)
    vw = sub.add_parser("viewer")
    vw.add_argument("out")
    sub.add_parser("runs")
    a = ap.parse_args(argv)
    if a.cmd == "validate":
        from . import stage0_validation
        print(stage0_validation.run(with_brian2=not a.no_brian2).dir)
    elif a.cmd == "calibrate":
        from ..memory.calibration import calibrate, default_calibration_path
        from ..storage import RunRecord
        rec = RunRecord("calibration", {"target_kc_fraction": 0.075, "target_mbon_hz": 30.0, "pn_max_hz": 150.0,
                                        "readout_mbons": ["MBON11", "MBON16", "MBON17"], "n_odors": 24,
                                        "seed": 12345, "outer_iterations": 3})
        cal = calibrate(out=rec.log)
        cal.save(default_calibration_path())
        rec.save_json("metrics.json", cal.__dict__)
        rec.finalize()
        print(json.dumps(cal.__dict__, indent=2, default=str))
        print(rec.dir)
    elif a.cmd == "stage1":
        from . import stage1
        print(stage1.run(quick=a.quick).dir)
    elif a.cmd == "phase2":
        from . import phase2
        phase2.main([a.what] + ([] if a.workers is None else ["--workers", str(a.workers)]))
    elif a.cmd == "stage2":
        from . import stage2
        stage2.main([a.what] + ([] if a.workers is None else ["--workers", str(a.workers)]))
    elif a.cmd == "viewer":
        from .viewer import make_viewer
        print(make_viewer(a.out))
    elif a.cmd == "runs":
        root = Path(__file__).resolve().parents[2] / "runs"
        for d in sorted(root.glob("*")):
            print(d.name)


if __name__ == "__main__":
    main()
