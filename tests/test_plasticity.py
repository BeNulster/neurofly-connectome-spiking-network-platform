"""Tests of the synaptic learning engine."""
import numpy as np
import pytest

from neurofly.core import LIFParams, LIFPopulation, Network, SpikeGeneratorPopulation

# postsynaptic neuron whose synaptic drive is cleared at each spike, so that a
# strong forcing input produces exactly one spike
ONE_SHOT = LIFParams(reset_channels_on_spike=True)
from neurofly.plasticity import STDP, DopamineSTDP, HebbianCoincidence, Neuromodulator


def stdp_pairing(delta_t, A_plus=0.01, A_minus=0.012, tau=20.0, w0=1.0, rule_cls=STDP, **kw):
    """One pre spike and one (forced) post spike separated by delta_t = t_post - t_pre."""
    net = Network(dt=0.1, seed=0)
    pre = net.add(SpikeGeneratorPopulation("pre", 1))
    force = net.add(SpikeGeneratorPopulation("force", 1))
    post = net.add(LIFPopulation("post", 1, ONE_SHOT))
    pr = net.connect(pre, post, [0], [0], [w0], delay=0.0, plastic=True)
    net.connect(force, post, [0], [0], [5000.0], delay=0.0)
    if rule_cls is STDP:
        rule = STDP(pr, A_plus=A_plus, A_minus=A_minus, tau_plus=tau, tau_minus=tau, w_max=10.0, **kw)
    else:
        rule = rule_cls(pr, A=A_plus, tau=tau, w_max=10.0, **kw)
    net.add(rule)
    net.build()
    t_pre = 100.0
    t_post = t_pre + delta_t
    pre.set_spikes([t_pre], [0])
    force.set_spikes([t_post - net.dt], [0])  # forcing input -> spike one step later
    net.run(300.0, label="pairing")
    return pr.w[0, 0] - w0, net


@pytest.mark.parametrize("delta_t", [-40.0, -10.0, -0.5, 0.0, 0.5, 10.0, 40.0])
def test_stdp_window_matches_theory(delta_t):
    A_plus, A_minus, tau = 0.01, 0.012, 20.0
    dw, _ = stdp_pairing(delta_t, A_plus, A_minus, tau)
    expected = A_plus * np.exp(-delta_t / tau) if delta_t >= 0 else -A_minus * np.exp(delta_t / tau)
    assert dw == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_hebbian_is_symmetric():
    dw_pos, _ = stdp_pairing(10.0, rule_cls=HebbianCoincidence)
    dw_neg, _ = stdp_pairing(-10.0, rule_cls=HebbianCoincidence)
    assert dw_pos > 0 and dw_neg > 0
    assert dw_pos == pytest.approx(dw_neg, rel=1e-9)


def test_learning_log_records_changes():
    _, net = stdp_pairing(-10.0)
    entry = net.learning_log[-1]
    assert entry["label"] == "pairing"
    assert entry["sum_dw_neg"][0] < 0 and entry["sum_dw_pos"][0] == 0
    assert entry["n_depression_updates"][0] == 1


def test_stdp_hard_bounds():
    net = Network(dt=0.1, seed=0)
    pre = net.add(SpikeGeneratorPopulation("pre", 1))
    post = net.add(LIFPopulation("post", 1, ONE_SHOT))
    pr = net.connect(pre, post, [0], [0], [0.5], delay=0.0, plastic=True)
    force = net.add(SpikeGeneratorPopulation("force", 1))
    net.connect(force, post, [0], [0], [5000.0], delay=0.0)
    net.add(STDP(pr, A_plus=0.3, A_minus=0.0, w_max=1.0))
    net.build()
    pre.set_spikes(np.arange(20) * 10.0, np.zeros(20, int))
    # force a post spike shortly after each pre spike (spikes separated by > refractory)
    force.set_spikes(np.arange(20) * 10.0 + 1.0, np.zeros(20, int))
    net.run(250.0)
    assert pr.w[0, 0] == pytest.approx(1.0)


# --------------------------------------------------- dopamine rule ----
def da_net(batch=1, tau_pre=100.0, tau_da=100.0, A_dep=0.1, A_pot=0.05):
    net = Network(dt=0.1, batch=batch, seed=0)
    kc = net.add(SpikeGeneratorPopulation("kc", 3))
    dan = net.add(SpikeGeneratorPopulation("dan", 1))
    mbon = net.add(LIFPopulation("mbon", 1))
    pr = net.connect(kc, mbon, [0, 1, 2], [0, 0, 0], [1.0, 1.0, 1.0], delay=0.0, plastic=True)
    mod = net.add(Neuromodulator("DA", dan, [[1.0]], tau=tau_da))
    # synapse from kc 2 is outside any modulated compartment
    rule = net.add(DopamineSTDP(pr, mod, syn_compartment=[0, 0, -1], tau_pre=tau_pre,
                                A_dep=A_dep, A_pot=A_pot, w_max_factor=2.0))
    net.build()
    return net, kc, dan, pr, rule


def test_forward_pairing_depresses_exactly():
    net, kc, dan, pr, _ = da_net()
    kc.set_spikes([10.0, 10.0], [0, 2])
    dan.set_spikes([50.0], [0])
    net.run(200.0, label="forward")
    w = pr.w[0]
    expected = 1.0 - 0.1 * np.exp(-(50.0 - 10.0) / 100.0) * 1.0
    assert w[0] == pytest.approx(expected, rel=1e-9)
    assert w[1] == 1.0          # this KC never spiked
    assert w[2] == 1.0          # unmodulated synapse


def test_backward_pairing_potentiates_exactly():
    net, kc, dan, pr, _ = da_net()
    dan.set_spikes([10.0], [0])
    kc.set_spikes([50.0], [0])
    net.run(200.0)
    expected = 1.0 + 0.05 * np.exp(-(50.0 - 10.0) / 100.0) * (2.0 - 1.0)
    assert pr.w[0, 0] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("which", ["kc_only", "da_only"])
def test_no_coincidence_no_change(which):
    net, kc, dan, pr, _ = da_net()
    if which == "kc_only":
        kc.set_spikes(np.arange(10) * 5.0, np.zeros(10, int))
    else:
        dan.set_spikes(np.arange(10) * 5.0, np.zeros(10, int))
    net.run(100.0)
    assert np.all(pr.w == 1.0)


def test_plasticity_mask_freezes_selected_replicates():
    net, kc, dan, pr, rule = da_net(batch=2)
    rule.set_enabled([1.0, 0.0])
    kc.set_spikes([10.0, 10.0], [0, 0], [0, 1])
    dan.set_spikes([30.0, 30.0], [0, 0], [0, 1])
    net.run(100.0)
    assert pr.w[0, 0] < 1.0
    assert pr.w[1, 0] == 1.0


def test_recovery_relaxes_towards_initial_weights():
    net = Network(dt=0.1, seed=0)
    kc = net.add(SpikeGeneratorPopulation("kc", 1))
    dan = net.add(SpikeGeneratorPopulation("dan", 1))
    mbon = net.add(LIFPopulation("mbon", 1))
    pr = net.connect(kc, mbon, [0], [0], [1.0], delay=0.0, plastic=True)
    mod = net.add(Neuromodulator("DA", dan, [[1.0]], tau=100.0))
    net.add(DopamineSTDP(pr, mod, [0], tau_pre=100.0, A_dep=0.5, A_pot=0.0, recovery_tau=1000.0))
    net.build()
    kc.set_spikes([1.0], [0])
    dan.set_spikes([2.0], [0])
    net.run(5.0)
    w_after = pr.w[0, 0]
    assert w_after < 0.6
    net.elapse(1000.0)
    assert (pr.w[0, 0] - 1.0) == pytest.approx((w_after - 1.0) * np.exp(-1.0), rel=1e-9)
