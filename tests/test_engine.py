"""Unit tests of the simulation engine against analytical solutions."""
import numpy as np
import pytest

from neurofly.core import (
    AdExParams, AdExPopulation, Channel, GradedParams, GradedPopulation, LIFParams, LIFPopulation,
    Network, PoissonPopulation, SpikeGeneratorPopulation, SpikeMonitor, StateMonitor,
)
from neurofly.core.projections import gather_rows


def lif_net(params=None, n=1, batch=1, dt=0.1):
    net = Network(dt=dt, batch=batch, seed=1)
    pop = net.add(LIFPopulation("lif", n, params or LIFParams()))
    return net, pop


# ---------------------------------------------------------------- LIF ---
@pytest.mark.parametrize("drive", [7.5, 9.0, 12.0, 20.0, 40.0])
def test_lif_interspike_interval_matches_analytic(drive):
    """Constant drive D: ISI = t_ref + tau_m ln(D / (D - theta)) (within one time step)."""
    p = LIFParams()
    net, pop = lif_net(p)
    mon = net.add(SpikeMonitor(pop))
    net.build()
    pop.drive[:] = drive
    net.run(400.0)
    t = mon.t
    assert len(t) > 3
    isi = np.diff(t)
    theta = p.v_th - p.v_rest
    analytic = p.t_ref + p.tau_m * np.log(drive / (drive - theta))
    assert np.all(np.abs(isi - analytic) <= net.dt + 1e-9), (isi[:5], analytic)


def test_lif_subthreshold_drive_never_spikes():
    p = LIFParams()
    net, pop = lif_net(p)
    mon = net.add(SpikeMonitor(pop))
    net.build()
    pop.drive[:] = (p.v_th - p.v_rest) * 0.999
    net.run(500.0)
    assert mon.t.size == 0
    assert pop.v.max() < p.v_th


@pytest.mark.parametrize("params", [LIFParams(), LIFParams(channels=(Channel("syn", 20.0),))])
def test_lif_psp_matches_closed_form(params):
    """A single presynaptic spike produces the exact difference-of-exponentials PSP."""
    net = Network(dt=0.1, seed=0)
    src = net.add(SpikeGeneratorPopulation("src", 1))
    post = net.add(LIFPopulation("post", 1, params))
    W = 3.0
    net.connect(src, post, [0], [0], [W], delay=1.8)
    sm = net.add(StateMonitor(post, "v"))
    net.build()
    src.set_spikes([1.0], [0])
    net.run(60.0)
    t = sm.t
    v = sm.values[:, 0, 0]
    # spike emitted at step 10, delivered (g += W) after the threshold stage of
    # step 28; the state recorded at step m (t = (m + 1) dt) has integrated for
    # (m - 28) dt since delivery.
    t_del = 1.0 + 1.8
    tm, ts = params.tau_m, params.channels[0].tau
    s = np.clip(t - t_del - net.dt, 0.0, None)
    if np.isclose(tm, ts):
        an = W * (s / tm) * np.exp(-s / tm)
    else:
        an = W * ts / (ts - tm) * (np.exp(-s / ts) - np.exp(-s / tm))
    an = params.v_rest + an
    assert np.max(np.abs(v - an)) < 1e-10


def test_delay_and_sign():
    net = Network(dt=0.1, seed=0)
    src = net.add(SpikeGeneratorPopulation("src", 2))
    post = net.add(LIFPopulation("post", 2))
    net.connect(src, post, [0, 1], [0, 1], [2.0, -2.0], delay=1.8)
    sm = net.add(StateMonitor(post, "v"))
    net.build()
    src.set_spikes([1.0, 1.0], [0, 1])
    net.run(10.0)
    v = sm.values[:, 0, :]
    first_change = np.argmax(np.abs(v - (-52.0)) > 1e-12, axis=0)
    # spike at step 10, delivered at step 28, first integration effect at step 29
    assert np.all(first_change == 29)
    assert v[40, 0] > -52.0 and v[40, 1] < -52.0


def test_refractory_holds_voltage():
    p = LIFParams()
    net, pop = lif_net(p)
    sm = net.add(StateMonitor(pop, "v"))
    mon = net.add(SpikeMonitor(pop))
    net.build()
    pop.drive[:] = 100.0
    net.run(20.0)
    steps = mon.steps
    assert np.all(np.diff(steps) >= pop.n_ref)
    v = sm.values[:, 0, 0]
    s0 = steps[0]
    assert np.all(v[s0:s0 + pop.n_ref] == p.v_reset)


def test_shiu_mode_resets_and_freezes_synaptic_drive():
    p = LIFParams.shiu2024()
    net = Network(dt=0.1, seed=0)
    src = net.add(SpikeGeneratorPopulation("src", 1))
    post = net.add(LIFPopulation("post", 1, p))
    net.connect(src, post, [0], [0], [2000.0], delay=0.0)
    net.build()
    src.set_spikes([0.0], [0])
    net.run(0.1)  # input arrives, but the neuron cannot spike before the next integration
    assert post.g[0, 0, 0] == pytest.approx(2000.0)
    net.run(0.1)  # integrates and spikes -> g reset to 0
    assert post.spikes[0, 0]
    assert post.g[0, 0, 0] == 0.0


# --------------------------------------------------------------- other ---
def test_gather_rows():
    indptr = np.array([0, 2, 2, 5, 6])
    idx, counts = gather_rows(indptr, np.array([2, 0, 3, 1]))
    assert idx.tolist() == [2, 3, 4, 0, 1, 5]
    assert counts.tolist() == [3, 2, 1, 0]


def test_poisson_rate_and_reproducibility():
    def run(seed):
        net = Network(dt=0.1, batch=3, seed=seed)
        pois = net.add(PoissonPopulation("p", 200, rate=50.0))
        mon = net.add(SpikeMonitor(pois))
        net.run(1000.0)
        return mon
    m1, m2, m3 = run(7), run(7), run(8)
    counts = m1.counts()
    rate = counts.mean() / 1.0           # 1 s of simulation
    se = np.sqrt(50.0 / counts.size)     # Poisson standard error of the mean count
    assert abs(rate - 50.0) < 5 * se
    assert np.array_equal(m1.t, m2.t) and np.array_equal(m1.i, m2.i)
    assert not (m1.t.size == m3.t.size and np.array_equal(m1.t, m3.t))
    # replicates receive independent noise
    assert not np.array_equal(counts[0], counts[1])


def test_batch_replicates_are_independent_of_each_other():
    """Identical deterministic input to every replicate gives identical output."""
    net = Network(dt=0.1, batch=4, seed=0)
    src = net.add(SpikeGeneratorPopulation("src", 5))
    post = net.add(LIFPopulation("post", 3))
    rng = np.random.default_rng(0)
    pre, postix = rng.integers(0, 5, 20), rng.integers(0, 3, 20)
    net.connect(src, post, pre, postix, rng.uniform(1, 6, 20), delay=1.0)
    mon = net.add(SpikeMonitor(post))
    net.build()
    times = np.repeat(np.arange(10) * 2.0, 5)
    idx = np.tile(np.arange(5), 10)
    b = np.concatenate([np.full(times.size, k) for k in range(4)])
    src.set_spikes(np.tile(times, 4), np.tile(idx, 4), b)
    net.run(40.0)
    c = mon.counts()
    assert c.sum() > 0
    assert all(np.array_equal(c[0], c[k]) for k in range(1, 4))


def test_projection_gain_ablates_per_replicate():
    net = Network(dt=0.1, batch=2, seed=0)
    src = net.add(SpikeGeneratorPopulation("src", 1))
    post = net.add(LIFPopulation("post", 1))
    pr = net.connect(src, post, [0], [0], [5.0], delay=0.0)
    sm = net.add(StateMonitor(post, "v"))
    net.build()
    pr.set_gain([1.0, 0.0])
    src.set_spikes([0.0, 0.0], [0, 0], [0, 1])
    net.run(10.0)
    v = sm.values[:, :, 0]
    assert v[:, 0].max() > -52.0 + 0.5
    assert np.all(v[:, 1] == -52.0)


def test_graded_release_and_transmission():
    gp = GradedParams(v_rest=-52.0, v_release=-52.0, gain=0.1, r_max=0.5)
    net = Network(dt=0.1, seed=0)
    g = net.add(GradedPopulation("graded", 1, gp))
    post = net.add(LIFPopulation("post", 1))
    net.connect(g, post, [0], [0], [-1.0], delay=0.0)
    net.build()
    g.drive[:] = 2.0
    net.run(200.0)
    assert g.release[0, 0] == pytest.approx(0.1 * 2.0, rel=1e-3)   # steady state v - v_rest = drive
    # postsynaptic drive steady state: g = w * release * dt / (1 - exp(-dt / tau_syn))
    expected = -1.0 * 0.2 * net.dt / (1.0 - np.exp(-net.dt / 5.0))
    assert post.g[0, 0, 0] == pytest.approx(expected, rel=1e-3)
    g.drive[:] = 100.0
    net.run(200.0)
    assert g.release[0, 0] == pytest.approx(0.5)


def test_adex_spike_frequency_adaptation():
    net = Network(dt=0.05, seed=0)
    pop = net.add(AdExPopulation("adex", 2, AdExParams()))
    mon = net.add(SpikeMonitor(pop))
    net.build()
    pop.set_current_pA([[1000.0, 1000.0]])
    net.run(500.0)
    tr = mon.spike_trains()
    isi = np.diff(tr[0])
    assert isi.size > 5
    assert isi[-1] > 1.5 * isi[0]          # adaptation lengthens ISIs
    # without adaptation (a = b = 0) the ISI is constant after the first spike
    net2 = Network(dt=0.05, seed=0)
    pop2 = net2.add(AdExPopulation("eif", 1, AdExParams(a=0.0, b=0.0)))
    mon2 = net2.add(SpikeMonitor(pop2))
    net2.build()
    pop2.set_current_pA(1000.0)
    net2.run(300.0)
    isi2 = np.diff(mon2.t)
    assert np.ptp(isi2[1:]) <= net2.dt + 1e-9
