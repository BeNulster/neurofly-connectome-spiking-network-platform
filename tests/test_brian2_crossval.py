"""Spike-for-spike cross-validation of the engine against Brian2.

Skipped automatically when Brian2 is not installed.
"""
import numpy as np
import pytest

pytest.importorskip("brian2")

from neurofly.core import LIFParams  # noqa: E402
from neurofly.validation import reference as ref  # noqa: E402


@pytest.mark.parametrize("shiu_mode", [True, False])
def test_recurrent_lif_network_matches_brian2(shiu_mode):
    spec = ref.random_recurrent_spec(seed=11, duration=400.0)
    params = LIFParams.shiu2024() if shiu_mode else LIFParams()
    ours = ref.run_neurofly_recurrent(spec, params)
    theirs = ref.run_brian2_recurrent(spec, shiu_mode=shiu_mode)
    cmp = ref.compare_spikes(ours, theirs)
    assert cmp["n_a"] > 200, "scenario should be active enough to be a meaningful test"
    assert cmp["identical"], cmp
    # Brian2's StateMonitor samples at the start of a step, ours at the end:
    # our sample k and Brian2's sample k + 1 refer to the same time point.
    assert np.max(np.abs(ours["v"][:-1] - theirs["v"][1:])) < 1e-6


def test_adex_matches_brian2_euler():
    ours, theirs = ref.run_adex_pair()
    cmp = ref.compare_spikes(ours, theirs)
    assert cmp["n_a"] > 10
    assert cmp["identical"], cmp


def test_stdp_matches_brian2():
    r = ref.run_stdp_pair()
    assert r["post_ours"].size > 5
    assert np.array_equal(r["post_ours"], r["post_ref"])
    assert np.max(np.abs(r["w_ours"] - r["w_ref"])) < 1e-9
    assert np.max(np.abs(r["w_ours"] - r["w_init"])) > 0.1  # learning actually happened
