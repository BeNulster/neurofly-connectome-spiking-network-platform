"""Stage 0: validation of the simulation engine.

Hypothesis-free checks that the engine computes what it claims to compute:

V1  LIF firing rate vs constant drive matches the closed-form f-I curve.
V2  Postsynaptic potential matches the closed-form difference of exponentials.
V3  Spike-for-spike agreement with Brian2 (independent simulator) for a random
    recurrent E/I network, in both the published Shiu et al. (2024) semantics
    and NEUROFLY's default physiological semantics; AdEx (Euler) agreement.
V4  STDP weight change vs spike-time difference matches the analytical window,
    and final STDP weights match Brian2 after 2 s of Poisson input.
V5  Dopamine-timing rule: weight change vs KC-dopamine interval matches its
    closed form (forward pairing depresses, backward pairing potentiates).
V6  Performance of the connectome mushroom-body circuit.
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from ..core import LIFParams, LIFPopulation, Network, SpikeGeneratorPopulation, SpikeMonitor, StateMonitor
from ..plasticity import STDP, DopamineSTDP, Neuromodulator
from ..storage import RunRecord
from ..viz import style
from ..viz.style import BLUE, INK2, ORANGE, plt


def fi_curve(drives):
    p = LIFParams()
    net = Network(dt=0.1, batch=1, seed=0)
    pop = net.add(LIFPopulation("lif", len(drives), p))
    mon = net.add(SpikeMonitor(pop))
    net.build()
    pop.drive[0] = drives
    net.run(2000.0)
    rate = mon.counts(500.0, 2000.0)[0] / 1.5
    theta = p.v_th - p.v_rest
    with np.errstate(divide="ignore", invalid="ignore"):
        an = np.where(drives > theta, 1000.0 / (p.t_ref + p.tau_m * np.log(drives / (drives - theta))), 0.0)
    return rate, an


def psp_trace(W=3.0):
    p = LIFParams()
    net = Network(dt=0.1, seed=0)
    src = net.add(SpikeGeneratorPopulation("src", 1))
    post = net.add(LIFPopulation("post", 1, p))
    net.connect(src, post, [0], [0], [W], delay=1.8)
    sm = net.add(StateMonitor(post, "v"))
    net.build()
    src.set_spikes([1.0], [0])
    net.run(80.0)
    t = sm.t
    v = sm.values[:, 0, 0]
    s = np.clip(t - 2.8 - net.dt, 0.0, None)
    ts, tm = p.channels[0].tau, p.tau_m
    an = p.v_rest + W * ts / (ts - tm) * (np.exp(-s / ts) - np.exp(-s / tm))
    return t, v, an


def stdp_window(deltas, A_plus=0.01, A_minus=0.012, tau=20.0):
    out = []
    one_shot = LIFParams(reset_channels_on_spike=True)
    for dt_ in deltas:
        net = Network(dt=0.1, seed=0)
        pre = net.add(SpikeGeneratorPopulation("pre", 1))
        force = net.add(SpikeGeneratorPopulation("force", 1))
        post = net.add(LIFPopulation("post", 1, one_shot))
        pr = net.connect(pre, post, [0], [0], [1.0], delay=0.0, plastic=True)
        net.connect(force, post, [0], [0], [5000.0], delay=0.0)
        net.add(STDP(pr, A_plus=A_plus, A_minus=A_minus, tau_plus=tau, tau_minus=tau, w_max=10.0))
        net.build()
        pre.set_spikes([100.0], [0])
        force.set_spikes([100.0 + dt_ - net.dt], [0])
        net.run(300.0)
        out.append(pr.w[0, 0] - 1.0)
    d = np.asarray(deltas)
    an = np.where(d >= 0, A_plus * np.exp(-d / tau), -A_minus * np.exp(d / tau))
    return np.asarray(out), an


def da_window(intervals, tau_pre=300.0, tau_da=300.0, A_dep=0.02, A_pot=0.005):
    """Weight change for one KC spike and one dopamine pulse; interval = t_DA - t_KC."""
    out = []
    for iv in intervals:
        net = Network(dt=0.1, seed=0)
        kc = net.add(SpikeGeneratorPopulation("kc", 1))
        dan = net.add(SpikeGeneratorPopulation("dan", 1))
        mbon = net.add(LIFPopulation("mbon", 1))
        pr = net.connect(kc, mbon, [0], [0], [1.0], delay=0.0, plastic=True)
        mod = net.add(Neuromodulator("DA", dan, [[1.0]], tau=tau_da))
        net.add(DopamineSTDP(pr, mod, [0], tau_pre=tau_pre, A_dep=A_dep, A_pot=A_pot, w_max_factor=2.0))
        net.build()
        t_kc = 1500.0
        kc.set_spikes([t_kc], [0])
        dan.set_spikes([t_kc + iv], [0])
        net.run(3500.0)
        out.append(pr.w[0, 0] - 1.0)
    iv = np.asarray(intervals)
    an = np.where(iv > 0, -A_dep * np.exp(-iv / tau_pre), A_pot * np.exp(iv / tau_da) * (2.0 - 1.0))
    return np.asarray(out), an


def performance():
    from ..biodata.mushroom_body import MBConfig, MushroomBody
    from ..memory.calibration import MBCalibration, default_calibration_path
    from ..sensory import OdorSpace

    cal = MBCalibration.load(default_calibration_path())
    res = []
    for B in (1, 8, 32, 64):
        mb = MushroomBody(cal.apply(MBConfig(batch=B, seed=0)))
        mb.set_odor(OdorSpace(mb.n_pn_types).random(np.random.default_rng(0), B))
        t0 = time.perf_counter()
        mb.net.run(200.0)
        el = time.perf_counter() - t0
        res.append({"batch": B, "neurons_per_replicate": int(sum(p.n for p in mb.net.populations.values())),
                    "connections_per_replicate": int(sum(p.n_syn for p in mb.net.projections)),
                    "em_synapses_per_replicate": int(sum(p.meta.get("n_synapses_total", 0) for p in mb.net.projections)),
                    "wall_s_per_sim_s": el / 0.2, "replicate_sim_s_per_wall_s": B * 0.2 / el})
    return res


def run(root=None, with_brian2: bool = True) -> RunRecord:
    rec = RunRecord("stage0_validation", {"stage": 0, "with_brian2": with_brian2}, root=root)
    m = {}
    # V1
    drives = np.linspace(6.0, 40.0, 69)
    rate, an = fi_curve(drives)
    err = np.abs(rate - an)
    m["V1_fi_curve"] = {"max_abs_error_hz": float(err.max()), "max_rel_error_suprathreshold":
                        float(np.max(err[an > 0] / an[an > 0])), "n_drives": len(drives)}
    rec.log(f"V1 f-I: max |error| {err.max():.3f} Hz")
    # V2
    t, v, van = psp_trace()
    m["V2_psp"] = {"max_abs_error_mV": float(np.max(np.abs(v - van))), "peak_mV": float(v.max() + 52.0)}
    rec.log(f"V2 PSP: max |error| {m['V2_psp']['max_abs_error_mV']:.2e} mV")
    # V3
    if with_brian2:
        from ..validation import reference as ref
        spec = ref.random_recurrent_spec(seed=11, duration=1000.0)
        v3 = {}
        for mode, params in (("shiu2024", LIFParams.shiu2024()), ("physiological", LIFParams())):
            ours = ref.run_neurofly_recurrent(spec, params)
            th = ref.run_brian2_recurrent(spec, shiu_mode=(mode == "shiu2024"))
            cmp = ref.compare_spikes(ours, th)
            cmp["max_abs_v_diff_mV"] = float(np.max(np.abs(ours["v"][:-1] - th["v"][1:])))
            v3[mode] = cmp
            rec.log(f"V3 Brian2 {mode}: {cmp['n_common']}/{cmp['n_a']} spikes identical, "
                    f"max |dv| {cmp['max_abs_v_diff_mV']:.2e} mV")
            if mode == "shiu2024":
                keep = (ours, th)
        ours_a, th_a = ref.run_adex_pair()
        v3["adex_euler"] = ref.compare_spikes(ours_a, th_a)
        r = ref.run_stdp_pair()
        v3["stdp_weights"] = {"max_abs_weight_diff_mV": float(np.max(np.abs(r["w_ours"] - r["w_ref"]))),
                              "post_spikes_identical": bool(np.array_equal(r["post_ours"], r["post_ref"])),
                              "mean_abs_weight_change_mV": float(np.mean(np.abs(r["w_ours"] - r["w_init"])))}
        v3["network"] = {"n": spec.n, "n_inputs": spec.n_in, "n_input_synapses": int(spec.in_pre.size),
                         "n_recurrent_synapses": int(spec.rec_pre.size), "duration_ms": spec.duration}
        m["V3_brian2"] = v3
        rec.log(f"V3 AdEx identical: {v3['adex_euler']['identical']}; STDP max |dw| "
                f"{v3['stdp_weights']['max_abs_weight_diff_mV']:.2e} mV")
    # V4
    deltas = np.array([-80, -60, -40, -30, -20, -15, -10, -5, -2, -0.5, 0, 0.5, 2, 5, 10, 15, 20, 30, 40, 60, 80.0])
    w_sim, w_an = stdp_window(deltas)
    m["V4_stdp_window"] = {"max_abs_error": float(np.max(np.abs(w_sim - w_an)))}
    # V5
    ivs = np.array([-1200, -900, -600, -400, -200, -100, -50, -20, 20, 50, 100, 200, 400, 600, 900, 1200.0])
    d_sim, d_an = da_window(ivs)
    m["V5_dopamine_window"] = {"max_abs_error": float(np.max(np.abs(d_sim - d_an)))}
    rec.log(f"V4 STDP window max err {m['V4_stdp_window']['max_abs_error']:.2e}; "
            f"V5 DA window max err {m['V5_dopamine_window']['max_abs_error']:.2e}")
    # V6
    m["V6_performance"] = performance()
    for r6 in m["V6_performance"]:
        rec.log(f"V6 batch {r6['batch']}: {r6['replicate_sim_s_per_wall_s']:.2f} replicate-seconds per wall second")
    rec.save_json("metrics.json", m)

    # ------------------------------------------------------------ figure
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.2))
    ax = axs[0, 0]
    ax.plot(drives, an, color=BLUE, label="closed form")
    ax.scatter(drives[::2], rate[::2], s=26, color=ORANGE, edgecolors="white", linewidths=1.5, zorder=3,
               label="simulated")
    ax.set_xlabel("constant drive R·I (mV above rest)")
    ax.set_ylabel("firing rate (Hz)")
    ax.set_title("V1  LIF f–I curve")
    style.subtitle(ax, f"max error {err.max():.2f} Hz (one-step discretisation)")
    ax.legend(loc="lower right")
    ax = axs[0, 1]
    ax.plot(t, van + 52.0, color=BLUE, label="closed form")
    ax.plot(t[::8], v[::8] + 52.0, "o", color=ORANGE, ms=4, label="simulated")
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("depolarisation (mV)")
    ax.set_title("V2  Postsynaptic potential")
    style.subtitle(ax, f"max error {m['V2_psp']['max_abs_error_mV']:.1e} mV")
    ax.legend(loc="upper right")
    ax = axs[0, 2]
    if with_brian2:
        ours, th = keep
        dtt = spec.dt
        ax.scatter(ours["steps"] * dtt, ours["i"], s=9, marker="|", color=BLUE, linewidths=1.2, label="NEUROFLY")
        ax.scatter(th["steps"] * dtt, th["i"] + 0.35, s=9, marker="|", color=ORANGE, linewidths=1.2, label="Brian2")
        ax.set_xlim(0, 300)
        ax.set_xlabel("time (ms)")
        ax.set_ylabel("neuron")
        ax.set_title("V3  Same network in two simulators")
        s3 = m["V3_brian2"]["shiu2024"]
        style.subtitle(ax, f"{s3['n_common']}/{s3['n_a']} spikes identical over {spec.duration:.0f} ms "
                           f"(Shiu 2024 semantics)")
        ax.legend(loc="upper right", markerscale=3)
        ax.grid(False)
    ax = axs[1, 0]
    dd = np.linspace(deltas.min(), deltas.max(), 400)
    ax.plot(dd, np.where(dd >= 0, 0.01 * np.exp(-dd / 20), -0.012 * np.exp(dd / 20)), color=BLUE, label="closed form")
    ax.scatter(deltas, w_sim, s=26, color=ORANGE, edgecolors="white", linewidths=1.5, zorder=3, label="simulated")
    ax.axhline(0, color=style.AXIS, lw=1)
    ax.set_xlabel("t_post − t_pre (ms)")
    ax.set_ylabel("Δw (mV)")
    ax.set_title("V4  STDP window")
    ax.legend(loc="lower right")
    ax = axs[1, 1]
    ii = np.linspace(ivs.min(), ivs.max(), 600)
    ax.plot(ii, np.where(ii > 0, -0.02 * np.exp(-ii / 300), 0.005 * np.exp(ii / 300)), color=BLUE,
            label="closed form")
    ax.scatter(ivs, d_sim, s=26, color=ORANGE, edgecolors="white", linewidths=1.5, zorder=3, label="simulated")
    ax.axhline(0, color=style.AXIS, lw=1)
    ax.set_xlabel("t_dopamine − t_KC (ms)")
    ax.set_ylabel("Δw / w0")
    ax.set_title("V5  Dopamine-timing rule (KC→MBON)")
    style.subtitle(ax, "KC before dopamine depresses; dopamine before KC potentiates")
    ax.legend(loc="lower right")
    ax = axs[1, 2]
    perf = m["V6_performance"]
    ax.plot([p["batch"] for p in perf], [p["replicate_sim_s_per_wall_s"] for p in perf], color=BLUE)
    ax.scatter([p["batch"] for p in perf], [p["replicate_sim_s_per_wall_s"] for p in perf], s=30, color=BLUE,
               edgecolors="white", linewidths=1.5, zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("replicates simulated in parallel")
    ax.set_ylabel("simulated seconds per wall-clock second")
    ax.set_title("V6  Throughput, connectome mushroom body")
    style.subtitle(ax, f"{perf[0]['neurons_per_replicate']:,} neurons, {perf[0]['connections_per_replicate']:,} "
                       f"connections ({perf[0]['em_synapses_per_replicate']:,} EM synapses); 2 CPU cores")
    fig.tight_layout(h_pad=2.5, w_pad=2.0)
    rec.save_figure(fig, "stage0_validation")
    plt.close(fig)
    rec.finalize()
    return rec


if __name__ == "__main__":
    run()
