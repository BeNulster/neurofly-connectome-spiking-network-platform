"""Stage 2 pipeline smoke test on a tiny design, plus unit checks of the numerosity analyses."""
import json

import numpy as np
import pytest

from neurofly.numeracy import analysis as A
from neurofly.numeracy import task as T


def test_readout_selection_is_connectome_derived():
    sel = T.select_visual_readout()
    assert sel["mbon_type"] == "MBON05" and sel["dan_types"] == ("PAM08", "PAM07")
    assert sum(sel["dan_shares"][d] for d in sel["dan_types"]) >= 0.8
    cc = T.compartment_candidates()
    assert cc["five_available"] is False and len(cc["suitable"]) == 4


def test_stimulus_plan_is_balanced_and_held_out():
    plan = T.StimulusPlan(per_pair=4, n_pairings=2, n_test=3, seed=5)
    assert plan.batch == 32
    for p in range(len(T.PAIRS)):
        m = plan.pair_idx == p
        assert plan.reward_larger[m].sum() == 2
    # no test image equals any training image
    train = np.concatenate([x.images for x in plan.train_rew + plan.train_unrew])
    test = np.concatenate([x.images for s in T.SETS for x in plan.test_large[s] + plan.test_small[s]])
    flat_tr = {im.tobytes() for im in train}
    assert not any(im.tobytes() in flat_tr for im in test)
    assert all(np.all(plan.test_small["constant_area"][0].n < plan.test_large["constant_area"][0].n) for _ in [0])


def test_choice_scoring_and_ties():
    resp = {"large": {s: np.array([[5, 3], [5, 3]]) for s in T.SETS},
            "small": {s: np.array([[7, 3], [7, 3]]) for s in T.SETS}}
    r = {"resp": resp, "reward_larger": np.array([True, False])}
    ch = A.network_choices(r)
    assert ch["correct"]["random"].tolist() == [[1.0, 0.5], [0.0, 0.5]]
    assert ch["tie"]["random"][:, 1].all()


def test_p22_detects_ratio_effect_with_clustered_permutation():
    rng = np.random.default_rng(0)
    pair_idx = np.repeat(np.arange(8), 12)
    ratio = np.array([b / a for a, b in T.PAIRS])[pair_idx]
    p_correct = 0.5 + 0.4 * np.log(ratio) / np.log(5)
    c = (rng.random((96, 10)) < p_correct[:, None]).astype(float)
    ties = np.zeros_like(c, bool)
    res = A.p22({"constant_area": c}, {"constant_area": ties}, pair_idx, n_perm=500)
    assert res["slope"] > 0 and res["p_permutation"] < 0.05 and res["P2.2_pass"]
    flat = (rng.random((96, 10)) < 0.7).astype(float)
    null = A.p22({"constant_area": flat}, {"constant_area": ties}, pair_idx, n_perm=500)
    assert null["p_permutation"] > 0.05 and not null["P2.2_pass"]


def test_stage2_pipeline_tiny(tmp_path, monkeypatch):
    from neurofly.experiments import stage2 as S
    import neurofly.baselines as NB
    cal = S.load_calibration()
    monkeypatch.setattr(S, "PER_PAIR", 2)
    monkeypatch.setattr(S, "N_PAIRINGS", 1)
    monkeypatch.setattr(S, "N_TEST", 2)
    monkeypatch.setattr(S, "BASELINE_TRAIN_PER_SET", 4)
    sel = T.select_visual_readout()
    tiny = [T.T21Config(pathway=pw, condition=c, per_pair=2, n_pairings=1, n_test=2, image_ms=20.0,
                        us_onset_ms=10.0, test_ms=20.0, seed=7, scale_vpn_kc=cal.scale_vpn_kc, pn_gain=cal.pn_gain,
                        readout=sel["mbon_type"], dan_types=sel["dan_types"], frontend_seed=S.FRONTEND_SEED)
            for pw, c in S.CONDITIONS]
    monkeypatch.setattr(S, "t21_configs", lambda cal, sel: tiny)
    monkeypatch.setattr(S, "PLAN_SEED", 7)
    fast_cv = lambda X, y, grid=None, k=5, seed=0: {"model": NB.LogisticL2(1.0).fit(X, y), "l2": 1.0,
                                                    "cv_accuracy": float("nan"), "cv_loglik": float("nan")}
    monkeypatch.setattr(NB, "cv_logistic", fast_cv)
    rec = S.run(root=tmp_path, workers=2)
    m = json.loads((rec.dir / "metrics.json").read_text())
    assert set(m["conditions"]) == {"A_trained", "A_plasticity_off", "A_shuffled_labels", "B_trained",
                                    "B_plasticity_off"}
    for k in ("P2.1_pass", "P2.2_pass", "P2.3_pass", "stage2_pass"):
        assert isinstance(m[k], bool)
    assert {"confound_model", "luminance_matched", "pixel_logistic_matched", "pixel_logistic_data_rich",
            "rate_mb_visual_size", "rate_mb_olfactory_size"} <= set(m["baselines"])
    for f in ("stage2_accuracy", "stage2_baselines_and_confounds", "stage2_stimuli_and_untrained_response"):
        assert (rec.dir / "figures" / f"{f}.png").exists()
