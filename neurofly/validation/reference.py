"""Reference simulations for engine validation.

Each scenario is built twice from the same random specification: once with
NEUROFLY's engine and once with Brian2 (if installed), and the outputs are
compared spike-for-spike.  Inputs are deterministic spike trains on the time
grid so that both simulators receive identical input.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core import (
    AdExParams, AdExPopulation, LIFParams, LIFPopulation, Network, SpikeGeneratorPopulation,
    SpikeMonitor, StateMonitor,
)
from ..plasticity import STDP

W_SYN = 0.275  # mV per synapse (Shiu et al. 2024)


@dataclass
class RecurrentSpec:
    n_in: int
    n: int
    in_pre: np.ndarray
    in_post: np.ndarray
    in_w: np.ndarray
    rec_pre: np.ndarray
    rec_post: np.ndarray
    rec_w: np.ndarray
    in_times: np.ndarray
    in_idx: np.ndarray
    duration: float
    dt: float
    delay: float


def grid_spike_trains(rng, n, rate_hz, duration, dt):
    """Poisson-like spike trains with at most one spike per neuron per step, on the dt grid."""
    n_steps = int(round(duration / dt))
    mask = rng.random((n_steps, n)) < rate_hz * dt * 1e-3
    steps, idx = np.nonzero(mask)
    return steps * dt, idx


def random_recurrent_spec(seed=0, n_in=40, n=80, p_in=0.25, p_rec=0.1, frac_inh=0.25,
                          duration=500.0, dt=0.1, delay=1.8, in_rate=40.0) -> RecurrentSpec:
    """Random E/I recurrent LIF network with connectome-like weights (synapse count x 0.275 mV)."""
    rng = np.random.default_rng(seed)

    def pairs(n_pre, n_post, p, no_self=False):
        m = rng.random((n_pre, n_post)) < p
        if no_self:
            np.fill_diagonal(m, False)
        return np.nonzero(m)

    ip, iq = pairs(n_in, n, p_in)
    in_w = rng.geometric(0.12, ip.size) * W_SYN
    rp, rq = pairs(n, n, p_rec, no_self=True)
    inh = rng.random(n) < frac_inh
    rec_w = rng.geometric(0.15, rp.size) * W_SYN * np.where(inh[rp], -1.0, 1.0)
    t, i = grid_spike_trains(rng, n_in, in_rate, duration, dt)
    return RecurrentSpec(n_in, n, ip, iq, in_w, rp, rq, rec_w, t, i, duration, dt, delay)


# ------------------------------------------------------------- NEUROFLY ---
def run_neurofly_recurrent(spec: RecurrentSpec, params: LIFParams, record_v=(0, 1, 2)):
    net = Network(dt=spec.dt, seed=0)
    inp = net.add(SpikeGeneratorPopulation("inp", spec.n_in))
    neu = net.add(LIFPopulation("neu", spec.n, params))
    net.connect(inp, neu, spec.in_pre, spec.in_post, spec.in_w, delay=spec.delay)
    net.connect(neu, neu, spec.rec_pre, spec.rec_post, spec.rec_w, delay=spec.delay)
    mon = net.add(SpikeMonitor(neu))
    sm = net.add(StateMonitor(neu, "v", index=list(record_v)))
    net.build()
    inp.set_spikes(spec.in_times, spec.in_idx)
    net.run(spec.duration)
    return {"steps": mon.steps, "i": mon.i, "v": sm.values[:, 0, :], "t_v": sm.t}


# --------------------------------------------------------------- Brian2 ---
def _brian():
    import brian2 as b2
    b2.prefs.codegen.target = "numpy"
    b2.prefs.logging.console_log_level = "WARNING"
    return b2


def run_brian2_recurrent(spec: RecurrentSpec, shiu_mode: bool, record_v=(0, 1, 2)):
    b2 = _brian()
    ms, mV = b2.ms, b2.mV
    b2.start_scope()
    b2.defaultclock.dt = spec.dt * ms
    ns = {"v_0": -52 * mV, "v_rst": -52 * mV, "v_th": -45 * mV, "t_mbr": 20 * ms, "tau": 5 * ms}
    g_flag = " (unless refractory)" if shiu_mode else ""
    eqs = f"""
    dv/dt = (v_0 - v + g) / t_mbr : volt (unless refractory)
    dg/dt = -g / tau : volt{g_flag}
    """
    reset = "v = v_rst; g = 0*mV" if shiu_mode else "v = v_rst"
    neu = b2.NeuronGroup(spec.n, eqs, threshold="v > v_th", reset=reset, refractory=2.2 * ms,
                         method="linear", namespace=ns)
    neu.v = -52 * mV
    inp = b2.SpikeGeneratorGroup(spec.n_in, spec.in_idx, spec.in_times * ms)
    s_in = b2.Synapses(inp, neu, "w : volt", on_pre="g += w", delay=spec.delay * ms)
    s_in.connect(i=spec.in_pre, j=spec.in_post)
    s_in.w = spec.in_w * mV
    s_rec = b2.Synapses(neu, neu, "w : volt", on_pre="g += w", delay=spec.delay * ms)
    s_rec.connect(i=spec.rec_pre, j=spec.rec_post)
    s_rec.w = spec.rec_w * mV
    mon = b2.SpikeMonitor(neu)
    sm = b2.StateMonitor(neu, "v", record=list(record_v))
    net = b2.Network(neu, inp, s_in, s_rec, mon, sm)
    net.run(spec.duration * ms)
    steps = np.round(np.asarray(mon.t / ms) / spec.dt).astype(np.int64)
    return {"steps": steps, "i": np.asarray(mon.i, dtype=np.int64), "v": np.asarray(sm.v / mV).T}


def compare_spikes(a, b) -> dict:
    sa = set(zip(a["steps"].tolist(), a["i"].tolist()))
    sb = set(zip(b["steps"].tolist(), b["i"].tolist()))
    common = len(sa & sb)
    return {"n_a": len(sa), "n_b": len(sb), "n_common": common,
            "jaccard": common / max(1, len(sa | sb)), "identical": sa == sb}


def first_divergence_ms(a, b, dt) -> float | None:
    """Time of the first spike present in one simulation but not the other."""
    sa = set(zip(a["steps"].tolist(), a["i"].tolist()))
    sb = set(zip(b["steps"].tolist(), b["i"].tolist()))
    diff = sa ^ sb
    if not diff:
        return None
    return min(s for s, _ in diff) * dt


# ---------------------------------------------------------------- AdEx ---
def run_adex_pair(currents_pA=(500.0, 800.0, 1200.0), duration=400.0, dt=0.05):
    """Single-compartment AdEx neurons under constant current, in both simulators."""
    p = AdExParams()
    net = Network(dt=dt, seed=0)
    pop = net.add(AdExPopulation("adex", len(currents_pA), p))
    mon = net.add(SpikeMonitor(pop))
    net.build()
    pop.set_current_pA(np.asarray(currents_pA)[None, :])
    net.run(duration)
    ours = {"steps": mon.steps, "i": mon.i}

    b2 = _brian()
    ms, mV, pA, nS, pF = b2.ms, b2.mV, b2.pA, b2.nS, b2.pF
    b2.start_scope()
    b2.defaultclock.dt = dt * ms
    ns = dict(C=p.C * pF, g_L=p.g_L * nS, E_L=p.E_L * mV, V_T=p.V_T * mV, delta_T=p.delta_T * mV,
              tau_w=p.tau_w * ms, a=p.a * nS, b=p.b * pA, V_r=p.V_r * mV, V_peak=p.V_peak * mV)
    eqs = """
    dv/dt = (g_L*(E_L - v) + g_L*delta_T*exp((v - V_T)/delta_T) + I - w)/C : volt
    dw/dt = (a*(v - E_L) - w)/tau_w : amp
    I : amp
    """
    G = b2.NeuronGroup(len(currents_pA), eqs, threshold="v > V_peak", reset="v = V_r; w += b",
                       method="euler", namespace=ns)
    G.v = p.E_L * mV
    G.I = np.asarray(currents_pA) * pA
    m = b2.SpikeMonitor(G)
    b2.Network(G, m).run(duration * ms)
    ref = {"steps": np.round(np.asarray(m.t / ms) / dt).astype(np.int64), "i": np.asarray(m.i, dtype=np.int64)}
    return ours, ref


# ---------------------------------------------------------------- STDP ---
def run_stdp_pair(seed=3, n_in=60, duration=2000.0, dt=0.1, rate=15.0, delay=1.0,
                  A_plus=0.05, A_minus=0.0525, tau=20.0, w_max=3.0):
    """STDP on input -> single LIF neuron synapses in both simulators; returns final weights."""
    rng = np.random.default_rng(seed)
    spk_t, spk_i = grid_spike_trains(rng, n_in, rate, duration, dt)
    w_init = rng.uniform(0.3, 1.0, n_in) * w_max

    net = Network(dt=dt, seed=0)
    inp = net.add(SpikeGeneratorPopulation("inp", n_in))
    post = net.add(LIFPopulation("post", 1, LIFParams()))
    pr = net.connect(inp, post, np.arange(n_in), np.zeros(n_in, int), w_init, delay=delay, plastic=True)
    net.add(STDP(pr, A_plus=A_plus, A_minus=A_minus, tau_plus=tau, tau_minus=tau, w_max=w_max))
    mon = net.add(SpikeMonitor(post))
    net.build()
    inp.set_spikes(spk_t, spk_i)
    net.run(duration, label="stdp")
    w_ours = pr.w[0][np.argsort(pr.pre_idx)].copy()
    post_steps_ours = mon.steps

    b2 = _brian()
    ms, mV = b2.ms, b2.mV
    b2.start_scope()
    b2.defaultclock.dt = dt * ms
    ns = {"v_0": -52 * mV, "v_rst": -52 * mV, "v_th": -45 * mV, "t_mbr": 20 * ms, "tau": 5 * ms,
          "taupre": tau * ms, "taupost": tau * ms, "Apre": A_plus * mV, "Apost": -A_minus * mV,
          "wmax": w_max * mV}
    neu = b2.NeuronGroup(1, """
        dv/dt = (v_0 - v + g) / t_mbr : volt (unless refractory)
        dg/dt = -g / tau : volt
        """, threshold="v > v_th", reset="v = v_rst", refractory=2.2 * ms, method="linear", namespace=ns)
    neu.v = -52 * mV
    G = b2.SpikeGeneratorGroup(n_in, spk_i, spk_t * ms)
    S = b2.Synapses(G, neu, """
        w : volt
        dapre/dt = -apre/taupre : volt (event-driven)
        dapost/dt = -apost/taupost : volt (event-driven)
        """, on_pre="""
        g += w
        apre += Apre
        w = clip(w + apost, 0*mV, wmax)
        """, on_post="""
        apost += Apost
        w = clip(w + apre, 0*mV, wmax)
        """, delay=delay * ms, namespace=ns)
    S.connect(i=np.arange(n_in), j=0)
    S.w = w_init * mV
    m = b2.SpikeMonitor(neu)
    b2.Network(neu, G, S, m).run(duration * ms)
    w_ref = np.asarray(S.w / mV)[np.argsort(np.asarray(S.i))]
    post_steps_ref = np.round(np.asarray(m.t / ms) / dt).astype(np.int64)
    return {"w_ours": w_ours, "w_ref": w_ref, "w_init": w_init,
            "post_ours": post_steps_ours, "post_ref": post_steps_ref}
