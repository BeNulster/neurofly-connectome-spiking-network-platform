"""Stage 1 orchestration: run the memory experiments, test the pre-registered
hypotheses, and write run records with figures.

Pre-registered hypotheses (written before running; see docs/ROADMAP.md):

H1  Forward pairing of an odor with PPL1-gamma1pedc dopamine selectively depresses the
    MBON-gamma1pedc>a/b (MBON11) response to that odor (memory index > 0); no
    selective change in odor-only, dopamine-unpaired and no-plasticity controls;
    backward pairing produces the opposite sign (Handler et al. 2019).
H2  KC representations of similar odors overlap more with APL feedback blocked, and
    learned discrimination of *similar* (not dissimilar) odors is worse with APL
    blocked (Lin et al. 2014).
H2b Response depression generalises to untrained odors in proportion to their
    similarity to the trained odor.
H3  Repeated odor exposure with odor-evoked PPL1-a'3 dopamine suppresses the MBON-a'3
    response to that odor while novel odors still evoke strong responses, so the
    a'3 response classifies familiar vs novel odors; no suppression without dopamine
    or without plasticity (Hattori et al. 2017).
H3b With an explicit passive recovery time constant, familiarity decays over the
    corresponding time scale (a consistency check of the forgetting mechanism, not a
    biological finding).
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np

from ..analysis import stats
from ..memory import experiments as X
from ..storage import RunRecord
from ..viz import style
from ..viz.plots import mean_ci_lines, raster, strip_with_ci
from ..viz.style import AXIS, BLUE, INK, INK2, MUTED, ORANGE, AQUA, YELLOW, plt


def _cfg(c) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(c).items()}


# ------------------------------------------------------------------ E1
def analyse_e1(r: dict) -> dict:
    m = X.e1_metrics(r)
    res = {"per_condition": {}, "vs_paired": {}}
    for name, d in m.items():
        t = stats.one_sample(f"{name}: memory index", d["memory_index"])
        res["per_condition"][name] = {
            "memory_index": t.as_dict(),
            "rel_change_csplus": stats.summarize(d["rel_change_csplus"]),
            "rel_change_csminus": stats.summarize(d["rel_change_csminus"]),
            "pi_pre": stats.summarize(d["pi_pre"]), "pi_post": stats.summarize(d["pi_post"]),
            "delta_pi": stats.one_sample(f"{name}: change in choice index", d["delta_pi"]).as_dict(),
            "rel_weight_change_csplus_kc_synapses": stats.summarize(d["rel_w_csplus_kcs"][~np.isnan(d["rel_w_csplus_kcs"])]),
            "rel_weight_change_other_kc_synapses": stats.summarize(d["rel_w_other_kcs"]),
        }
    names = [n for n in m if n != "paired"]
    tests = [stats.one_sample(f"paired - {n} (memory index, paired by odor pair)",
                              m["paired"]["memory_index"] - m[n]["memory_index"]) for n in names]
    adj = stats.holm([t.p_value for t in tests])
    for n, t, a in zip(names, tests, adj):
        t.p_holm = a
        res["vs_paired"][n] = t.as_dict()
    mi = {n: m[n]["memory_index"] for n in m}
    pc = res["per_condition"]
    res["H1_supported"] = bool(
        pc["paired"]["memory_index"]["statistic"] > 0 and pc["paired"]["memory_index"]["p_value"] < 0.05
        and all(res["vs_paired"][n]["p_holm"] < 0.05 for n in ("unpaired", "odor_only", "no_plasticity"))
        and pc["backward"]["memory_index"]["statistic"] < 0 and pc["backward"]["memory_index"]["p_value"] < 0.05)
    return res, m


def figure_e1(r, m, res, rec):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    labels = {"paired": "paired", "backward": "backward", "unpaired": "unpaired", "odor_only": "odor only",
              "no_plasticity": "no plasticity"}
    groups = {labels[n]: m[n]["memory_index"] for n in r["conditions"]}
    strip_with_ci(axs[0], groups, highlight="paired", ylabel="memory index (ΔCS− − ΔCS+)",
                  title="E1  Odor-specific memory after 3 pairings")
    style.subtitle(axs[0], f"MBON-γ1pedc>α/β response, n = {r['n_rep']} replicate flies per condition")
    ax = axs[1]
    d = m["paired"]
    n = r["n_rep"]
    pre_p, post_p = r["pre_plus"][:n].mean(1) / 0.3, r["post_plus"][:n].mean(1) / 0.3
    pre_m, post_m = r["pre_minus"][:n].mean(1) / 0.3, r["post_minus"][:n].mean(1) / 0.3
    for k in range(n):
        ax.plot([0, 1], [pre_p[k], post_p[k]], color=BLUE, alpha=0.35, lw=1.2)
        ax.plot([2, 3], [pre_m[k], post_m[k]], color=MUTED, alpha=0.45, lw=1.2)
    ax.plot([0, 1], [pre_p.mean(), post_p.mean()], color=BLUE, lw=2.5, marker="o", ms=7, mec="white", label="CS+")
    ax.plot([2, 3], [pre_m.mean(), post_m.mean()], color=INK2, lw=2.5, marker="o", ms=7, mec="white", label="CS−")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["CS+\nbefore", "CS+\nafter", "CS−\nbefore", "CS−\nafter"])
    ax.grid(False, axis="x")
    ax.set_ylabel("MBON-γ1pedc>α/β response (Hz)")
    ax.set_title("Paired condition")
    style.subtitle(ax, "each line = one replicate fly")
    ax.legend(loc="upper right")
    ax = axs[2]
    groups_w = {"KCs active\nfor CS+": d["rel_w_csplus_kcs"] * 100, "other\nKCs": d["rel_w_other_kcs"] * 100}
    strip_with_ci(ax, groups_w, highlight="KCs active\nfor CS+", ylabel="KC→MBON weight change (%)",
                  title="Where the memory is stored")
    style.subtitle(ax, "synapses onto MBON-γ1pedc>α/β, paired condition")
    fig.tight_layout(w_pad=2.5)
    rec.save_figure(fig, "E1_conditioning")
    plt.close(fig)


# ------------------------------------------------------------------ E2
def analyse_e2(r: dict) -> dict:
    c = r["config"]
    pre_p, pre_m = r["pre_plus"].mean(1), r["pre_minus"].mean(1)
    post_p, post_m = r["post_plus"].mean(1), r["post_minus"].mean(1)
    mi = (post_m / np.maximum(pre_m, 1e-9) - 1) - (post_p / np.maximum(pre_p, 1e-9) - 1)
    res = {"levels": {}, "intact_vs_blocked": {}}
    tests = []
    for si, s in enumerate(c.similarities):
        lv = {}
        for ai, a in enumerate(c.apl):
            sel = (r["sim_idx"] == si) & (r["apl_idx"] == ai)
            lv[a] = {"memory_index": stats.one_sample(f"sim {s} {a}", mi[sel]).as_dict(),
                     "kc_fraction": stats.summarize(r["kc_fraction"][sel]),
                     "kc_corr": stats.summarize(r["kc_corr"][sel]),
                     "kc_jaccard": stats.summarize(r["kc_jaccard"][sel]),
                     "odor_cosine": stats.summarize(r["similarity"][sel])}
        res["levels"][str(s)] = lv
        sel_i = (r["sim_idx"] == si) & (~r["blocked"])
        sel_b = (r["sim_idx"] == si) & (r["blocked"])
        t = stats.one_sample(f"sim {s}: intact - blocked memory index (paired by odor pair)", mi[sel_i] - mi[sel_b])
        tests.append((str(s), t))
        tc = stats.one_sample(f"sim {s}: blocked - intact KC correlation", r["kc_corr"][sel_b] - r["kc_corr"][sel_i])
        res["intact_vs_blocked"][str(s) + "_kc_corr"] = tc.as_dict()
    adj = stats.holm([t.p_value for _, t in tests])
    for (s, t), a in zip(tests, adj):
        t.p_holm = a
        res["intact_vs_blocked"][s + "_memory_index"] = t.as_dict()
    hi, lo = str(max(c.similarities)), str(min(c.similarities))
    res["H2_supported"] = bool(res["intact_vs_blocked"][hi + "_memory_index"]["statistic"] > 0
                               and res["intact_vs_blocked"][hi + "_memory_index"]["p_holm"] < 0.05
                               and res["intact_vs_blocked"][lo + "_memory_index"]["p_holm"] >= 0.05)
    return res, mi


def figure_e2(r, mi, res, r2b, rec):
    c = r["config"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.0))
    sims = np.array(c.similarities)
    for ai, (a, col) in enumerate(zip(c.apl, (BLUE, ORANGE))):
        corr = np.array([r["kc_corr"][(r["sim_idx"] == si) & (r["apl_idx"] == ai)] for si in range(len(sims))]).T
        mis = np.array([mi[(r["sim_idx"] == si) & (r["apl_idx"] == ai)] for si in range(len(sims))]).T
        name = "APL intact" if a == "intact" else "APL blocked"
        mean_ci_lines(axs[0], sims, {name: corr}, colors={name: col}, label_ends=False)
        mean_ci_lines(axs[1], sims, {name: mis}, colors={name: col}, label_ends=False)
    axs[0].set_xlabel("odor similarity (cosine of PN input)")
    axs[0].set_ylabel("KC response correlation")
    axs[0].set_title("E2  KC representations overlap")
    style.subtitle(axs[0], "Pearson r of KC spike counts, odor pair")
    axs[0].legend(loc="upper left")
    axs[1].axhline(0, color=AXIS, lw=1)
    axs[1].set_xlabel("odor similarity (cosine of PN input)")
    axs[1].set_ylabel("memory index (ΔA′ − ΔA)")
    axs[1].set_title("Learned discrimination A+ vs A′−")
    style.subtitle(axs[1], f"n = {c.n_replicates} odor pairs per point; band = 95% bootstrap CI")
    axs[1].legend(loc="upper right")
    # E2b generalisation
    ax = axs[2]
    cfg = r2b["config"]
    pre, post = r2b["pre"], r2b["post"]
    rel = post / np.maximum(pre, 1e-9) - 1
    for a, col in zip(cfg.apl, (BLUE, ORANGE)):
        sel = r2b["blocked"] == (a == "blocked")
        x = r2b["similarity"][sel].mean(0)
        name = "APL intact" if a == "intact" else "APL blocked"
        mean_ci_lines(ax, x, {name: rel[sel] * 100}, colors={name: col}, label_ends=False)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xlabel("similarity of test odor to trained odor A")
    ax.set_ylabel("MBON-γ1pedc>α/β response change (%)")
    ax.set_title("E2b  Generalisation gradient")
    style.subtitle(ax, f"after 3 pairings with A; n = {cfg.n_replicates} replicates per line")
    ax.legend(loc="lower left")
    fig.tight_layout(w_pad=2.5)
    rec.save_figure(fig, "E2_discrimination_generalisation")
    plt.close(fig)


def analyse_e2b(r: dict) -> dict:
    cfg = r["config"]
    rel = r["post"] / np.maximum(r["pre"], 1e-9) - 1
    out = {}
    for a in cfg.apl:
        sel = r["blocked"] == (a == "blocked")
        x = r["similarity"][sel].mean(0)
        y = rel[sel]
        slope_per_rep = np.array([np.polyfit(r["similarity"][sel][k], y[k], 1)[0] for k in range(sel.sum())])
        out[a] = {"mean_similarity": x.tolist(), "mean_rel_change": y.mean(0).tolist(),
                  "slope_rel_change_vs_similarity": stats.one_sample(f"{a}: slope", slope_per_rep).as_dict()}
    out["H2b_supported"] = bool(out["intact"]["slope_rel_change_vs_similarity"]["statistic"] < 0
                                and out["intact"]["slope_rel_change_vs_similarity"]["p_value"] < 0.05)
    return out


# ------------------------------------------------------------------ E3
def analyse_e3(r: dict) -> dict:
    n = r["n_rep"]
    res = {"per_condition": {}}
    for k, name in enumerate(r["conditions"]):
        s = slice(k * n, (k + 1) * n)
        fam = r["post"]["familiar"][s].astype(float)
        nov = np.mean([r["post"][f"novel{j + 1}"][s] for j in range(r["config"].n_novel)], axis=0)
        fam_pre = r["pre"]["familiar"][s].astype(float)
        sim = r["post"]["similar"][s].astype(float)
        fi = 1 - fam / np.maximum(nov, 1e-9)
        auc_rep = np.array([np.mean([(r["post"][f"novel{j + 1}"][s][b] > fam[b]) +
                                     0.5 * (r["post"][f"novel{j + 1}"][s][b] == fam[b])
                                     for j in range(r["config"].n_novel)]) for b in range(n)])
        pooled_auc = stats.roc_auc(np.concatenate([r["post"][f"novel{j + 1}"][s] for j in range(r["config"].n_novel)]),
                                   fam)
        res["per_condition"][name] = {
            "familiarity_index": stats.one_sample(f"{name}: familiarity index", fi).as_dict(),
            "auc_per_replicate": stats.summarize(auc_rep),
            "pooled_auc_novel_gt_familiar": pooled_auc,
            "familiar_rel_change": stats.summarize(fam / np.maximum(fam_pre, 1e-9) - 1),
            "similar_odor_index": stats.summarize(1 - sim / np.maximum(nov, 1e-9)),
            "exposure_curve_mean_hz": (r["exposure"][s].mean(0) / (r["config"].odor_ms / 1000)).tolist(),
        }
    pc = res["per_condition"]
    res["H3_supported"] = bool(pc["dopamine"]["familiarity_index"]["statistic"] > 0
                               and pc["dopamine"]["familiarity_index"]["p_value"] < 0.05
                               and pc["no_dopamine"]["familiarity_index"]["p_value"] >= 0.05
                               and pc["no_plasticity"]["familiarity_index"]["p_value"] >= 0.05)
    return res


def retention_curve(r: dict) -> dict:
    n = r["n_rep"]
    k = r["conditions"].index("dopamine")
    s = slice(k * n, (k + 1) * n)
    out = {}
    sets = {0.0: r["post"], **r["retention"]}
    for d, ts in sets.items():
        fam = ts["familiar"][s].astype(float)
        nov = np.mean([ts[f"novel{j + 1}"][s] for j in range(r["config"].n_novel)], axis=0)
        out[float(d)] = (1 - fam / np.maximum(nov, 1e-9))
    return out


def figure_e3(r, res, r3b, ret, rec):
    c = r["config"]
    n = r["n_rep"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.0))
    x = np.arange(1, c.n_exposures + 1)
    series, colors = {}, {}
    names = {"dopamine": "odor-evoked dopamine", "no_dopamine": "no dopamine", "no_plasticity": "no plasticity"}
    for k, (name, col) in enumerate(zip(r["conditions"], (BLUE, ORANGE, AQUA))):
        series[names[name]] = r["exposure"][k * n:(k + 1) * n] / (c.odor_ms / 1000)
        colors[names[name]] = col
    mean_ci_lines(axs[0], x, series, colors=colors, xlabel="exposure number", ylabel="MBON-α′3 response (Hz)",
                  title="E3  Repetition suppression", label_ends=False)
    style.subtitle(axs[0], f"same odor presented {c.n_exposures}x; n = {n} replicates per condition")
    axs[0].legend(loc="lower left")
    ax = axs[1]
    cats = ["familiar", "similar", "novel"]
    width = 0.24
    for k, (name, col) in enumerate(zip(r["conditions"], (BLUE, ORANGE, AQUA))):
        s = slice(k * n, (k + 1) * n)
        vals = [r["post"]["familiar"][s], r["post"]["similar"][s],
                np.mean([r["post"][f"novel{j + 1}"][s] for j in range(c.n_novel)], axis=0)]
        means = [v.mean() / (c.test_ms / 1000) for v in vals]
        cis = [stats.bootstrap_ci(v / (c.test_ms / 1000)) for v in vals]
        xs = np.arange(3) + (k - 1) * width
        ax.bar(xs, means, width=width * 0.85, color=col, label=names[name], zorder=2)
        for xx, (lo, hi) in zip(xs, cis):
            ax.plot([xx, xx], [lo, hi], color=INK, lw=1.5, zorder=3)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["familiar odor", f"similar odor\n(cos ≈ {c.similar_cosine})", "novel odors"])
    ax.grid(False, axis="x")
    ax.set_ylabel("MBON-α′3 response (Hz)")
    ax.set_title("Familiar vs novel after exposure")
    style.subtitle(ax, "test trials without dopamine; bars = mean, lines = 95% CI")
    ax.legend(loc="upper left")
    ax = axs[2]
    ds = sorted(ret)
    arr = np.array([ret[d] for d in ds]).T
    mean_ci_lines(ax, np.array(ds), {"familiarity index": arr}, colors={"familiarity index": BLUE},
                  label_ends=False)
    tau = r3b["config"].recovery_tau_ms / 1000
    tt = np.linspace(0, max(ds), 200)
    ax.plot(tt, arr.mean(0)[0] * np.exp(-tt / tau), color=INK2, lw=1.2, label=f"exp(−t/{tau:.0f} s) reference")
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xlabel("delay after familiarisation (s)")
    ax.set_ylabel("familiarity index (1 − R_fam / R_novel)")
    ax.set_title("E3b  Retention with assumed forgetting")
    style.subtitle(ax, f"recovery time constant {tau:.0f} s is an assumption, not a measurement")
    ax.legend(loc="upper right")
    fig.tight_layout(w_pad=2.5)
    rec.save_figure(fig, "E3_familiarity")
    plt.close(fig)


# ------------------------------------------------------- activity demo
def activity_demo(rec, seed: int = 1):
    """Single-replicate paired training trial with full spike recording (2D activity figure)."""
    from ..biodata.mushroom_body import MushroomBody
    from ..core import SpikeMonitor, StateMonitor
    from ..sensory import OdorSpace

    mb = MushroomBody(X.calibrated_config(batch=1, seed=seed))
    mons = {p: mb.net.add(SpikeMonitor(getattr(mb, p.lower()))) for p in ("PN", "KC", "MBON", "DAN")}
    apl = mb.net.add(StateMonitor(mb.apl, "release", every=10))
    odor = OdorSpace(mb.n_pn_types).random(np.random.default_rng(seed))
    mb.set_odor(None)
    mb.net.run(100.0)
    mb.set_odor(odor)
    mb.net.run(200.0)
    mb.set_dan(["PPL101"], 30.0)
    mb.net.run(300.0)
    mb.set_odor(None)
    mb.set_dan([], 0.0)
    mb.net.run(150.0)
    fig = plt.figure(figsize=(12, 6.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[4, 1], hspace=0.08)
    ax = fig.add_subplot(gs[0])
    groups = []
    for name in ("PN", "KC", "MBON"):
        mo = mons[name]
        groups.append((name, mo.t, mo.i, mo.pop.n))
    d_ix = mb.dan_index(["PPL101"])
    dm = np.isin(mons["DAN"].i, d_ix)
    groups.append(("DAN", mons["DAN"].t[dm], np.searchsorted(d_ix, mons["DAN"].i[dm]), len(d_ix)))
    raster(ax, groups, 0, 750, max_neurons=300, min_rows=55)
    ax.set_yticklabels([lab.replace("DAN\n(n=1)", "DAN\nPPL1-γ1pedc") for lab in
                        [t.get_text() for t in ax.get_yticklabels()]])
    ax.axvspan(100, 600, color=style.GRID, alpha=0.5, lw=0, zorder=0)
    ax.axvspan(300, 600, ymin=0.0, ymax=1.0, color=style.SEQ_BLUE[0], alpha=0.35, lw=0, zorder=0)
    ax.set_title("Connectome mushroom body during one odor–dopamine pairing")
    n_da = int(dm.sum())
    style.subtitle(ax, f"grey: odor 100–600 ms; blue: PPL1-γ1pedc dopamine neuron driven at 30 Hz, 300–600 ms "
                       f"({n_da} dopamine spikes in this example); FlyWire right hemisphere")
    ax.set_xlabel("")
    ax.tick_params(labelbottom=False)
    ax2 = fig.add_subplot(gs[1], sharex=ax)
    ax2.plot(apl.t, apl.values[:, 0, 0] * 1000, color=style.POPULATION_COLORS["APL"])
    ax2.set_ylabel("APL release\n(events/s)")
    ax2.set_xlabel("time (ms)")
    rec.save_figure(fig, "activity_raster")
    plt.close(fig)
    return {"kc_active_fraction": float((mons["KC"].counts(100, 600) > 0).mean()),
            "n_spikes": {k: int(v.t.size) for k, v in mons.items()}}


# ---------------------------------------------------------------- main
def run(root=None, quick: bool = False) -> RunRecord:
    e1c, e2c, e2bc, e3c = X.E1Config(), X.E2Config(), X.E2bConfig(), X.E3Config()
    e3bc = X.E3Config(conditions=("dopamine",), recovery_tau_ms=60_000.0, retention_delays_s=(15.0, 30.0, 60.0, 120.0, 240.0),
                      seed=271)
    if quick:
        e1c = X.E1Config(n_replicates=4, n_train=1, test_reps=1)
        e2c = X.E2Config(n_replicates=2, n_train=1, test_reps=1, similarities=(0.3, 0.9))
        e2bc = X.E2bConfig(n_replicates=3, n_train=1, morph_alphas=(0.0, 0.5, 1.0))
        e3c = X.E3Config(n_replicates=3, n_exposures=3, n_novel=2)
        e3bc = X.E3Config(conditions=("dopamine",), n_replicates=3, n_exposures=3, n_novel=2,
                          recovery_tau_ms=60_000.0, retention_delays_s=(30.0, 60.0), seed=271)
    config = {"E1": _cfg(e1c), "E2": _cfg(e2c), "E2b": _cfg(e2bc), "E3": _cfg(e3c), "E3b": _cfg(e3bc),
              "quick": quick}
    rec = RunRecord("stage1_memory" + ("_quick" if quick else ""), config, root=root)
    metrics = {}
    rec.log("activity demo")
    metrics["activity_demo"] = activity_demo(rec)
    rec.log("E1 associative conditioning")
    r1 = X.run_e1(e1c, log=rec.log)
    res1, m1 = analyse_e1(r1)
    metrics["E1"] = res1
    figure_e1(r1, m1, res1, rec)
    rec.save_json("provenance.json", r1["provenance"])
    rec.save_json("learning_log_E1.json", r1["learning_log"])
    rec.save_json("network_summary.json", r1["network_summary"])
    rec.log(f"E1 H1 supported: {res1['H1_supported']}")
    rec.log("E2 discrimination / APL")
    r2 = X.run_e2(e2c, log=rec.log)
    res2, mi2 = analyse_e2(r2)
    metrics["E2"] = res2
    rec.log(f"E2 H2 supported: {res2['H2_supported']}")
    rec.log("E2b generalisation")
    r2b = X.run_e2b(e2bc, log=rec.log)
    metrics["E2b"] = analyse_e2b(r2b)
    figure_e2(r2, mi2, res2, r2b, rec)
    rec.log("E3 familiarity")
    r3 = X.run_e3(e3c, log=rec.log)
    metrics["E3"] = analyse_e3(r3)
    rec.log(f"E3 H3 supported: {metrics['E3']['H3_supported']}")
    rec.log("E3b retention")
    r3b = X.run_e3(e3bc, log=rec.log)
    ret = retention_curve(r3b)
    metrics["E3b"] = {"recovery_tau_s": e3bc.recovery_tau_ms / 1000,
                      "familiarity_index_by_delay_s": {str(d): stats.summarize(v) for d, v in ret.items()}}
    figure_e3(r3, metrics["E3"], r3b, ret, rec)
    rec.save_json("metrics.json", metrics)
    rec.save_arrays(
        e1_pre_plus=r1["pre_plus"], e1_pre_minus=r1["pre_minus"], e1_post_plus=r1["post_plus"],
        e1_post_minus=r1["post_minus"], e1_rel_w_csplus=r1["rel_w_csplus_kcs"], e1_rel_w_other=r1["rel_w_other_kcs"],
        e2_similarity=r2["similarity"], e2_blocked=r2["blocked"], e2_kc_fraction=r2["kc_fraction"],
        e2_kc_corr=r2["kc_corr"], e2_pre_plus=r2["pre_plus"], e2_pre_minus=r2["pre_minus"],
        e2_post_plus=r2["post_plus"], e2_post_minus=r2["post_minus"],
        e2b_similarity=r2b["similarity"], e2b_pre=r2b["pre"], e2b_post=r2b["post"], e2b_blocked=r2b["blocked"],
        e3_exposure=r3["exposure"], **{f"e3_post_{k}": v for k, v in r3["post"].items()},
        **{f"e3_pre_{k}": v for k, v in r3["pre"].items()},
        **{f"e3b_fi_delay_{d:g}s": v for d, v in ret.items()})
    rec.log("wall-clock: " + ", ".join(f"{k} {v:.0f}s" for k, v in
                                        (("E1", r1["wallclock_s"]), ("E2", r2["wallclock_s"]),
                                         ("E2b", r2b["wallclock_s"]), ("E3", r3["wallclock_s"]),
                                         ("E3b", r3b["wallclock_s"]))))
    rec.finalize()
    return rec


if __name__ == "__main__":
    import sys
    run(quick="--quick" in sys.argv)
