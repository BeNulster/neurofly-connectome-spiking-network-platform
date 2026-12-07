"""Smoke tests of the Phase 2 runners with tiny designs (the real designs are pre-registered constants)."""
import json

import numpy as np

from neurofly.experiments import phase2 as P
from neurofly.memory import experiments as X

TINY = dict(n_train=1, test_reps=1, odor_ms=20.0, us_onset_ms=10.0, test_ms=10.0)


def test_r1_runner_writes_a_complete_record(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "R1_CONFIG", X.E1Config(n_replicates=4, conditions=("paired", "backward"),
                                                    reciprocal=True, seed=9, us_ms=10.0, gap_ms=5.0, **TINY))
    rec = P.run_r1(root=tmp_path)
    m = json.loads((rec.dir / "metrics.json").read_text())["R1"]
    assert set(m["per_condition"]) == {"paired", "backward"}
    assert isinstance(m["R1_pass"], bool)
    a = np.load(rec.dir / "arrays.npz")
    assert a["swapped"].tolist() == [False, True] * 4
    assert (rec.dir / "figures" / "R1_backward_pairing.png").exists()
    assert "metrics.json" in json.loads((rec.dir / "MANIFEST.json").read_text())


def test_r2_merge_and_analysis(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "R2_LEVELS", (0.3, 0.9))
    monkeypatch.setattr(P, "R2_SEEDS", (1, 2))
    monkeypatch.setattr(P, "R2_PAIRS_PER_LEVEL", 3)
    monkeypatch.setattr(P, "R2_N_PERM", 200)
    monkeypatch.setattr(P, "r2_chunk_configs", lambda: [
        X.E2Config(similarities=(s,), n_replicates=3, reciprocal=True, seed=sd, **TINY)
        for s, sd in zip((0.3, 0.9), (1, 2))])
    rec = P.run_r2(root=tmp_path, workers=2)
    m = json.loads((rec.dir / "metrics.json").read_text())["R2"]
    assert set(m["levels"]) == {"0.3", "0.9"}
    assert m["R2b_slope"]["n_pairs"] == 6
    a = np.load(rec.dir / "arrays.npz")
    # every odor pair appears once with APL intact and once blocked
    assert sorted(a["pair_id"][a["blocked"]]) == sorted(a["pair_id"][~a["blocked"]]) == list(range(6))
    # parallel and serial execution give identical results
    serial = P.merge_e2_chunks([P._run_e2(c) for c in P.r2_chunk_configs()], (0.3, 0.9))
    assert np.array_equal(serial["post_plus"], a["post_plus"])
