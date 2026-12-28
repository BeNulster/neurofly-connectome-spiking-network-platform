"""Structural tests of the connectome mushroom-body circuit and its calibration."""
import json

import numpy as np
import pytest

from neurofly.biodata.flywire import MBConnectome, default_dataset_path
from neurofly.biodata.mushroom_body import MBConfig, MushroomBody
from neurofly.core import SpikeCounter
from neurofly.memory.calibration import (MBCalibration, default_calibration_path, olfactory_kc_mask,
                                         visual_kc_mask)
from neurofly.sensory import OdorSpace


@pytest.fixture(scope="module")
def cx():
    return MBConnectome.load(default_dataset_path())


def test_dataset_matches_its_checksums(cx):
    import hashlib
    for name, digest in cx.provenance["files"].items():
        assert hashlib.sha256((cx.path / name).read_bytes()).hexdigest() == digest


def test_dataset_statistics_match_published_em_counts(cx):
    s = cx.summary
    assert s["counts"]["KC"] == 2597 and s["counts"]["APL"] == 1
    # distinct PN inputs per KC vs EM claw count 5.2 +/- 1.6 (Zheng et al. 2022)
    assert 4.5 < s["pn_inputs_per_kc"]["mean"] < 6.0
    assert s["kc_known_nt"] and all("acetylcholine" in k for k in s["kc_known_nt"])


def test_every_model_synapse_exists_in_the_connectome(cx):
    mb = MushroomBody(MBConfig(batch=1, plastic=True), connectome=cx)
    e = cx.edges.set_index(["pre", "post"]).n_syn
    for name, pr in mb.proj.items():
        pre_tab = mb.tables[pr.pre.name]
        post_tab = mb.tables[pr.post.name]
        pre_ids = pre_tab.root_id.values[pr.pre_idx]
        post_ids = post_tab.root_id.values[pr.post_idx]
        nsyn = e.loc[list(zip(pre_ids, post_ids))].values
        w = np.abs(pr.w0)
        gain = mb.kc_gain[pr.post_idx] if name == "PN->KC" else 1.0
        scale = pr.meta["scale"]
        assert np.allclose(w, nsyn * 0.275 * scale * gain), name


def test_signs_and_dopamine_mapping(cx):
    mb = MushroomBody(MBConfig(batch=1), connectome=cx)
    assert np.all(mb.proj["APL->KC"].w0 < 0)
    assert np.all(mb.proj["KC->MBON"].w0 > 0) and np.all(mb.proj["KC->APL"].w0 > 0)
    # PN->KC signs follow the connectome's transmitter prediction: a few ventral/multiglomerular
    # PNs are predicted GABA/glutamate (0.3% of PN->KC synapses) and stay inhibitory
    pn = mb.proj["PN->KC"]
    neg_syn = np.abs(pn.w0[pn.w0 < 0]).sum() / np.abs(pn.w0).sum()
    assert 0 < neg_syn < 0.01
    cols = mb.da_mapping.sum(axis=0)
    assert np.allclose(cols[cols > 0], 1.0)
    # connectome-derived compartment pairings that match the named compartments
    i11 = mb.mbon_index(["MBON11"])[0]
    assert mb.tables["DAN"].cell_type[np.argmax(mb.da_mapping[:, i11])] == "PPL101"
    i16 = mb.mbon_index(["MBON16"])[0]
    assert mb.tables["DAN"].cell_type[np.argmax(mb.da_mapping[:, i16])] == "PPL104"


def test_calibrated_circuit_reproduces_its_calibration(cx):
    """Re-measure the calibrated quantities with the stored calibration (guards against silent drift)."""
    cal = MBCalibration.load(default_calibration_path())
    odors = OdorSpace(len(sorted(cx.population("PN").cell_type.unique()))).random(
        np.random.default_rng(cal.seed), cal.n_odors)
    from dataclasses import replace
    cfg = cal.apply(MBConfig(batch=cal.n_odors, plastic=False, seed=cal.seed))
    mb = MushroomBody(cfg, connectome=cx)
    kc_c = mb.net.add(SpikeCounter(mb.kc))
    mb.set_odor(None)
    mb.net.run(50.0)
    mb.set_odor(odors)
    kc_c.reset()
    mb.net.run(300.0)
    kt = mb.tables["KC"].cell_type
    olf = olfactory_kc_mask(kt)
    frac = (kc_c.counts[:, olf] > 0).mean()
    assert frac == pytest.approx(cal.achieved_kc_fraction, abs=1e-12)
    assert 0.05 <= frac <= 0.10


def test_olfactory_kc_definition_excludes_visual_kcs(cx):
    """v0.1 bug: a prefix match on 'KCab' also captured the 61 visual KCab-p cells."""
    kc = cx.population("KC")
    olf = olfactory_kc_mask(kc.cell_type)
    vis = visual_kc_mask(kc.cell_type)
    assert not np.any(olf & vis)
    assert int((kc.cell_type == "KCab-p").sum()) == 61 and not olf[(kc.cell_type == "KCab-p").values].any()
    expected = kc.cell_type.isin(["KCg-m", "KCab"]) | kc.cell_type.str.startswith(("KCapbp", "KCa'b'"))
    assert np.array_equal(olf, expected.values)
    assert olf.sum() == 1120 + 799 + 174 + 160 + 132 + 1
    # visual KCs receive an order of magnitude fewer PN synapses than olfactory KCs
    pn = cx.population("PN")
    _, j, ns, _ = cx.edges_between(pn, kc)
    per_kc = np.bincount(j, weights=ns, minlength=len(kc))
    assert per_kc[vis].mean() < 0.1 * per_kc[olf].mean()


def test_degree_preserving_shuffle_of_pn_kc(cx):
    from neurofly.biodata.shuffle import degree_preserving_shuffle
    pn, kc = cx.population("PN"), cx.population("KC")
    i, j, ns, sg = cx.edges_between(pn, kc)
    i2, j2, ns2, sg2 = degree_preserving_shuffle(i, j, ns, sg, len(pn), seed=1)
    assert np.array_equal(j2, j) and np.array_equal(ns2, ns)
    # each KC keeps its multiset of synapse counts and gets no duplicate PN
    import pandas as pd
    d = pd.DataFrame({"pre": i2, "post": j2})
    assert not d.duplicated().any()
    # signs follow the (new) presynaptic PN
    sign_of = dict(zip(i, sg))
    assert all(sign_of.get(a, 1.0) == b for a, b in zip(i2, sg2))
    assert (i2 != i).mean() > 0.9
    again = degree_preserving_shuffle(i, j, ns, sg, len(pn), seed=1)
    assert np.array_equal(again[0], i2)
    # the circuit builder applies it and labels it artificial
    mb = MushroomBody(MBConfig(batch=1, pn_kc_shuffle_seed=1), connectome=cx)
    pr = mb.proj["PN->KC"]
    per_kc_real = np.bincount(j, weights=ns, minlength=len(kc))
    assert np.allclose(np.bincount(pr.post_idx, weights=np.abs(pr.w0) / mb.kc_gain[pr.post_idx] / 0.275,
                                   minlength=len(kc)), per_kc_real)
    assert any(c["kind"] == "artificial" and "shuffled" in c["name"] for c in mb.ledger.as_list())
