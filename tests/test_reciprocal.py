"""Reciprocal (counterbalanced) odor-role design for E1 and E2."""
import numpy as np

from neurofly.memory import experiments as X
from neurofly.sensory import OdorSpace


def test_swap_mask_alternates_and_is_prefix_balanced():
    m = X.reciprocal_swap_mask(6, True)
    assert m.tolist() == [False, True, False, True, False, True]
    assert not X.reciprocal_swap_mask(6, False).any()
    for k in range(2, 7, 2):
        assert X.reciprocal_swap_mask(k, True).sum() == k // 2


TINY_E1 = dict(n_replicates=2, n_train=1, test_reps=1, odor_ms=20.0, us_onset_ms=10.0, us_ms=10.0, gap_ms=5.0,
               test_ms=10.0, conditions=("paired", "backward"), seed=5)


def test_e1_reciprocal_swaps_cs_roles_and_keeps_rng_order():
    plain = X.run_e1(X.E1Config(**TINY_E1), log=lambda *_: None)
    recip = X.run_e1(X.E1Config(**TINY_E1, reciprocal=True), log=lambda *_: None)
    rng = np.random.default_rng(5)
    space = OdorSpace(plain["odors_csplus"].shape[1])
    o1, o2 = space.random(rng, 2), space.random(rng, 2)
    assert np.array_equal(plain["odors_csplus"], o1) and np.array_equal(plain["odors_csminus"], o2)
    assert np.array_equal(recip["odors_csplus"][0], o1[0]) and np.array_equal(recip["odors_csplus"][1], o2[1])
    assert np.array_equal(recip["odors_csminus"][1], o1[1])
    assert recip["swapped"].tolist() == [False, True, False, True]
    assert recip["pair_id"].tolist() == [0, 1, 0, 1]


def test_e2_reciprocal_swaps_trained_odor_within_pairs():
    kw = dict(similarities=(0.6,), n_replicates=2, n_train=1, test_reps=1, odor_ms=20.0, us_onset_ms=10.0,
              test_ms=10.0, seed=3)
    plain = X.run_e2(X.E2Config(**kw), log=lambda *_: None)
    recip = X.run_e2(X.E2Config(**kw, reciprocal=True), log=lambda *_: None)
    # pair 1 (second pair) swaps A and A' in both APL conditions; pair 0 is unchanged
    for b in range(4):
        k = plain["pair_id"][b]
        if k == 1:
            assert np.array_equal(recip["odors_plus"][b], plain["odors_minus"][b])
            assert recip["swapped"][b]
        else:
            assert np.array_equal(recip["odors_plus"][b], plain["odors_plus"][b])
    assert np.allclose(recip["similarity"], plain["similarity"])
