import numpy as np
import pytest

from neurofly.sensory.visual import GLYPHS, DoGRetina, DotArrayGenerator, render_glyph


@pytest.mark.parametrize("mode", ["constant_dot", "constant_area", "random"])
def test_dot_arrays_have_requested_number_and_no_overlap(mode):
    gen = DotArrayGenerator(size=32)
    rng = np.random.default_rng(0)
    for n in range(1, 6):
        d = gen.make(n, mode, rng)
        assert d.n == n and len(d.centres) == n
        for a in range(n):
            for b in range(a + 1, n):
                assert np.hypot(*(d.centres[a] - d.centres[b])) >= d.radii[a] + d.radii[b]


def test_area_controlled_set_decorrelates_total_area_from_number():
    gen = DotArrayGenerator(size=32)
    ds = gen.dataset(range(1, 6), "constant_area", per_number=20, seed=1)
    n = np.array([d.n for d in ds])
    area = np.array([d.total_area for d in ds])
    assert abs(np.corrcoef(n, area)[0, 1]) < 0.3        # area is not a proxy for number
    ds2 = gen.dataset(range(1, 6), "constant_dot", per_number=20, seed=1)
    area2 = np.array([d.total_area for d in ds2])
    assert np.corrcoef(n, area2)[0, 1] > 0.95           # in the uncontrolled set it is


def test_glyphs_render_and_differ():
    imgs = {k: render_glyph(k) for k in GLYPHS}
    for k, im in imgs.items():
        assert im.shape == (24, 24) and 0 < im.sum() < 24 * 24 * 0.5
    keys = list(imgs)
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            assert np.abs(imgs[keys[a]] - imgs[keys[b]]).sum() > 5


def test_retina_features_nonnegative():
    r = DoGRetina(size=32, grid=8)
    gen = DotArrayGenerator(size=32)
    f = r.features(gen.make(3, "constant_dot", np.random.default_rng(0)).image)
    assert f.shape == (128,) and np.all(f >= 0) and f.sum() > 0


def test_numerosity_sets_and_confound_audit():
    from neurofly.numeracy.stimuli import build_sets, confound_report
    sets = build_sets(per_number=10, seed=3)
    rep = confound_report(sets)
    assert rep["constant_dot"]["total_area"] > 0.95
    assert abs(rep["constant_area"]["total_area"]) < 0.3


def test_glyph_set_split():
    from neurofly.symbols.stimuli import build_glyph_set
    d = build_glyph_set(per_glyph=10, seed=0)
    assert d["images"].shape[0] == 80 and set(d["split"]) == {"train", "test"}
    assert len(d["names"]) == 8
