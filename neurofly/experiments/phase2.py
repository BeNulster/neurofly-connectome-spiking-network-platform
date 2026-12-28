"""Phase 2 (v0.2): confirmatory replications and exploratory robustness checks.

Confirmatory (pre-registered in docs/PREREG_phase2.md before any of these ran):

R1  Backward pairing.  E1 protocol, conditions paired (positive control) and
    backward, n = 32 odor pairs per condition, reciprocal odor roles.
    Pass: backward memory index < 0 with two-sided sign-flip p < .05.
R2  APL and odor similarity.  E2 protocol, 64 odor pairs per similarity level
    (cosine 0.3, 0.6, 0.8, 0.9), APL intact vs blocked, reciprocal odor roles.
    R2a: intact - blocked memory index > 0 at cosine 0.9 (Holm over 4 levels).
    R2b: OLS slope of (intact - blocked) on pair similarity > 0 (permutation test).

Exploratory (no confirmatory claims):

G   Robustness grid over plasticity parameters (A_pot/A_dep, tau_pre, tau_DA),
    E1 paired and backward, n = 16 pairs per cell.
W   Wiring control: degree-preserving shuffle of PN->KC partners vs the real
    connectome, E2 protocol with APL intact.

Every chunk of replicates (at most 128 per batch) has its own fixed seed, so
results do not depend on the number of worker processes.
"""
from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np

from ..analysis import stats
from ..memory import experiments as X
from ..storage import RunRecord
from ..viz import style
from ..viz.plots import mean_ci_lines, strip_with_ci
from ..viz.style import AXIS, BLUE, INK, INK2, MUTED, ORANGE, AQUA, YELLOW, plt
from .parallel import parallel_map

# ------------------------------------------------------------ pre-registered designs (do not edit)
R1_CONFIG = X.E1Config(n_replicates=32, conditions=("paired", "backward"), reciprocal=True, seed=41017)
R2_LEVELS = (0.3, 0.6, 0.8, 0.9)
R2_PAIRS_PER_LEVEL = 64
R2_SEEDS = (52001, 52002, 52003, 52004)        # one chunk (64 pairs x 2 APL conditions = 128) per level
R2_N_PERM = 20000

# ------------------------------------------------------------ exploratory designs
GRID_RATIOS = (0.25, 0.5, 1.0)                 # A_pot / A_dep, with A_dep fixed at its default 0.02
GRID_TAU_PRE = (150.0, 300.0, 600.0)
GRID_TAU_DA = (150.0, 300.0, 600.0)
GRID_SEED = 63001                              # same odors and noise in every cell (common random numbers)
GRID_N = 16
WIRING_SHUFFLE_SEEDS = (74001, 74002, 74003)
WIRING_SEED = 75001
WIRING_PAIRS_PER_LEVEL = 32


def _cfg(c) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(c).items()}


def _quiet(*_):
    return None


def _strip(r: dict, keep_log: bool = False) -> dict:
    """Drop bulky, non-essential entries before results cross process boundaries."""
    out = {k: v for k, v in r.items() if k not in ("network_summary",)}
    if not keep_log:
        out.pop("learning_log", None)
    return out


def _run_e1(cfg):
    return _strip(X.run_e1(cfg, log=_quiet), keep_log=True)


def _run_e2(cfg):
    return _strip(X.run_e2(cfg, log=_quiet), keep_log=False)


def e2_memory_index(r: dict) -> np.ndarray:
    pre_p, pre_m = r["pre_plus"].mean(1), r["pre_minus"].mean(1)
    post_p, post_m = r["post_plus"].mean(1), r["post_minus"].mean(1)
    return (post_m / np.maximum(pre_m, 1e-9) - 1) - (post_p / np.maximum(pre_p, 1e-9) - 1)


def merge_e2_chunks(chunks: list[dict], levels) -> dict:
    """Concatenate single-level E2 chunks into one result with global level and pair indices."""
    keys = ["similarity", "blocked", "swapped", "kc_fraction", "kc_corr", "kc_jaccard", "pre_plus", "pre_minus",
            "post_plus", "post_minus"]
    out = {k: np.concatenate([c[k] for c in chunks]) for k in keys}
    out["sim_idx"] = np.concatenate([np.full(len(c["similarity"]), k) for k, c in enumerate(chunks)])
    offs = np.cumsum([0] + [c["pair_id"].max() + 1 for c in chunks])
    out["pair_id"] = np.concatenate([c["pair_id"] + o for c, o in zip(chunks, offs)])
    out["levels"] = tuple(levels)
    out["provenance"] = chunks[0]["provenance"]
    out["wallclock_s"] = float(sum(c["wallclock_s"] for c in chunks))
    return out


# ======================================================================= R1
def analyse_r1(r: dict) -> dict:
    m = X.e1_metrics(r)
    res = {"per_condition": {}}
    for name, d in m.items():
        res["per_condition"][name] = {
            "memory_index": stats.one_sample(f"{name}: memory index", d["memory_index"]).as_dict(),
            "rel_change_csplus": stats.summarize(d["rel_change_csplus"]),
            "rel_change_csminus": stats.summarize(d["rel_change_csminus"]),
            "pi_pre": stats.summarize(d["pi_pre"]), "pi_post": stats.summarize(d["pi_post"]),
            "rel_weight_change_csplus_kc_synapses": stats.summarize(
                d["rel_w_csplus_kcs"][~np.isnan(d["rel_w_csplus_kcs"])]),
            "rel_weight_change_other_kc_synapses": stats.summarize(d["rel_w_other_kcs"]),
        }
        sw = r["swapped"][r["conditions"].index(name) * r["n_rep"]:(r["conditions"].index(name) + 1) * r["n_rep"]]
        res["per_condition"][name]["memory_index_by_role_assignment"] = {
            "original": stats.summarize(d["memory_index"][~sw]), "swapped": stats.summarize(d["memory_index"][sw])}
    res["paired_minus_backward"] = stats.one_sample(
        "paired - backward memory index (paired by odor pair)",
        m["paired"]["memory_index"] - m["backward"]["memory_index"]).as_dict()
    bk = res["per_condition"]["backward"]["memory_index"]
    pa = res["per_condition"]["paired"]["memory_index"]
    res["R1_pass"] = bool(bk["statistic"] < 0 and bk["p_value"] < 0.05)
    res["manipulation_check_paired_pass"] = bool(pa["statistic"] > 0 and pa["p_value"] < 0.05)
    return res, m


def figure_r1(r, m, res, rec):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.0), gridspec_kw={"width_ratios": [1, 1.3]})
    groups = {"paired": m["paired"]["memory_index"], "backward": m["backward"]["memory_index"]}
    strip_with_ci(axs[0], groups, highlight="backward", ylabel="memory index (ΔCS− − ΔCS+)",
                  title="R1  Backward pairing (confirmatory)")
    bk = res["per_condition"]["backward"]["memory_index"]
    style.subtitle(axs[0], f"n = {r['n_rep']} odor pairs per condition, reciprocal roles; backward p = "
                           f"{bk['p_value']:.3g}")
    ax = axs[1]
    x = np.arange(2)
    for k, (name, col) in enumerate((("paired", BLUE), ("backward", ORANGE))):
        d = m[name]
        means = [d["rel_change_csplus"].mean() * 100, d["rel_change_csminus"].mean() * 100]
        cis = [stats.bootstrap_ci(d["rel_change_csplus"] * 100), stats.bootstrap_ci(d["rel_change_csminus"] * 100)]
        xs = x + (k - 0.5) * 0.36
        ax.bar(xs, means, width=0.32, color=col, label=name, zorder=2)
        for xx, (lo, hi) in zip(xs, cis):
            ax.plot([xx, xx], [lo, hi], color=INK, lw=1.5, zorder=3)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(["CS+", "CS−"])
    ax.grid(False, axis="x")
    ax.set_ylabel("MBON-γ1pedc>α/β response change (%)")
    ax.set_title("Response change after training")
    style.subtitle(ax, "bars = mean, lines = 95% bootstrap CI")
    ax.legend(loc="lower left")
    fig.tight_layout(w_pad=2.5)
    rec.save_figure(fig, "R1_backward_pairing")
    plt.close(fig)


def run_r1(root=None) -> RunRecord:
    rec = RunRecord("phase2_R1_backward", {"R1": _cfg(R1_CONFIG), "prereg": "docs/PREREG_phase2.md"}, root=root)
    rec.log(f"R1: E1 protocol, conditions {R1_CONFIG.conditions}, n = {R1_CONFIG.n_replicates}, seed {R1_CONFIG.seed}")
    r = X.run_e1(R1_CONFIG, log=rec.log)
    res, m = analyse_r1(r)
    rec.save_json("metrics.json", {"R1": res})
    rec.save_json("provenance.json", r["provenance"])
    rec.save_json("learning_log_R1.json", r["learning_log"])
    rec.save_arrays(pre_plus=r["pre_plus"], pre_minus=r["pre_minus"], post_plus=r["post_plus"],
                    post_minus=r["post_minus"], swapped=r["swapped"], pair_id=r["pair_id"],
                    odor_cosine=r["odor_cosine"], rel_w_csplus=r["rel_w_csplus_kcs"],
                    rel_w_other=r["rel_w_other_kcs"], odors_csplus=r["odors_csplus"],
                    odors_csminus=r["odors_csminus"])
    figure_r1(r, m, res, rec)
    bk = res["per_condition"]["backward"]["memory_index"]
    rec.log(f"R1 backward MI {bk['statistic']:.4f}, p {bk['p_value']:.4g}, d_z {bk['effect_size']:.3f} -> "
            f"{'PASS' if res['R1_pass'] else 'FAIL'}; wall-clock {r['wallclock_s']:.0f} s")
    rec.finalize()
    return rec


# ======================================================================= R2
def r2_chunk_configs() -> list:
    return [X.E2Config(similarities=(s,), n_replicates=R2_PAIRS_PER_LEVEL, reciprocal=True, seed=seed)
            for s, seed in zip(R2_LEVELS, R2_SEEDS)]


def analyse_r2(r: dict) -> dict:
    mi = e2_memory_index(r)
    levels = r["levels"]
    res = {"levels": {}, "intact_minus_blocked": {}}
    tests, D_all, sim_all = [], [], []
    for si, s in enumerate(levels):
        lv = {}
        for a, blk in (("intact", False), ("blocked", True)):
            sel = (r["sim_idx"] == si) & (r["blocked"] == blk)
            lv[a] = {"memory_index": stats.one_sample(f"cos {s} {a}", mi[sel]).as_dict(),
                     "kc_fraction": stats.summarize(r["kc_fraction"][sel]),
                     "kc_corr": stats.summarize(r["kc_corr"][sel]),
                     "kc_jaccard": stats.summarize(r["kc_jaccard"][sel]),
                     "odor_cosine": stats.summarize(r["similarity"][sel])}
        res["levels"][str(s)] = lv
        si_i = np.flatnonzero((r["sim_idx"] == si) & ~r["blocked"])
        si_b = np.flatnonzero((r["sim_idx"] == si) & r["blocked"])
        si_i = si_i[np.argsort(r["pair_id"][si_i])]
        si_b = si_b[np.argsort(r["pair_id"][si_b])]
        assert np.array_equal(r["pair_id"][si_i], r["pair_id"][si_b])
        D = mi[si_i] - mi[si_b]
        tests.append((str(s), stats.one_sample(f"cos {s}: intact - blocked memory index (paired by odor pair)", D)))
        D_all.append(D)
        sim_all.append(r["similarity"][si_i])
        res["intact_minus_blocked"][str(s) + "_kc_corr_blocked_minus_intact"] = stats.one_sample(
            f"cos {s}: blocked - intact KC correlation", r["kc_corr"][si_b] - r["kc_corr"][si_i]).as_dict()
    adj = stats.holm([t.p_value for _, t in tests])
    for (s, t), a in zip(tests, adj):
        t.p_holm = a
        res["intact_minus_blocked"][s + "_memory_index"] = t.as_dict()
    D_all, sim_all = np.concatenate(D_all), np.concatenate(sim_all)
    slope, p_slope = stats.permutation_slope_test(sim_all, D_all, n_perm=R2_N_PERM, seed=0)
    res["R2b_slope"] = {"slope": slope, "p_permutation": p_slope, "n_pairs": int(len(D_all)),
                        "n_perm": R2_N_PERM, "x": "achieved cosine similarity of the odor pair",
                        "y": "memory index, APL intact minus APL blocked (same odor pair)"}
    hi = str(max(levels))
    t_hi = res["intact_minus_blocked"][hi + "_memory_index"]
    res["R2a_pass"] = bool(t_hi["statistic"] > 0 and t_hi["p_holm"] < 0.05)
    res["R2b_pass"] = bool(slope > 0 and p_slope < 0.05)
    return res, mi, D_all, sim_all


def figure_r2(r, mi, D, sim, res, rec):
    levels = np.array(r["levels"])
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for a, blk, col in (("APL intact", False, BLUE), ("APL blocked", True, ORANGE)):
        corr = np.array([r["kc_corr"][(r["sim_idx"] == si) & (r["blocked"] == blk)] for si in range(len(levels))]).T
        m_ = np.array([mi[(r["sim_idx"] == si) & (r["blocked"] == blk)] for si in range(len(levels))]).T
        mean_ci_lines(axs[0], levels, {a: corr}, colors={a: col}, label_ends=False)
        mean_ci_lines(axs[1], levels, {a: m_}, colors={a: col}, label_ends=False)
    axs[0].set_xlabel("odor similarity (cosine of PN input)")
    axs[0].set_ylabel("KC response correlation")
    axs[0].set_title("R2  KC representations")
    style.subtitle(axs[0], f"n = {R2_PAIRS_PER_LEVEL} odor pairs per point; band = 95% CI")
    axs[0].legend(loc="upper left")
    axs[1].axhline(0, color=AXIS, lw=1)
    axs[1].set_xlabel("odor similarity (cosine of PN input)")
    axs[1].set_ylabel("memory index (ΔA′ − ΔA)")
    axs[1].set_title("Learned discrimination")
    style.subtitle(axs[1], "reciprocal odor roles")
    axs[1].legend(loc="upper right")
    ax = axs[2]
    Dl = np.array([D[k * R2_PAIRS_PER_LEVEL:(k + 1) * R2_PAIRS_PER_LEVEL] for k in range(len(levels))]).T
    ax.scatter(sim, D, s=8, color=MUTED, alpha=0.5, linewidths=0, zorder=1, label="odor pairs")
    mean_ci_lines(ax, levels, {"mean, 95% CI": Dl}, colors={"mean, 95% CI": BLUE}, label_ends=False)
    sl = res["R2b_slope"]
    xx = np.linspace(levels.min(), levels.max(), 10)
    ax.plot(xx, D.mean() + sl["slope"] * (xx - sim.mean()), color=INK2, lw=1.2, ls="--", label="OLS fit")
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xlabel("odor similarity (cosine of PN input)")
    ax.set_ylabel("memory index, intact − blocked")
    ax.set_title("R2a/R2b  Effect of APL by similarity")
    style.subtitle(ax, f"slope {sl['slope']:.3f}, permutation p = {sl['p_permutation']:.3g}")
    ax.legend(loc="upper left")
    fig.tight_layout(w_pad=2.5)
    rec.save_figure(fig, "R2_apl_similarity")
    plt.close(fig)


def run_r2(root=None, workers: int | None = None) -> RunRecord:
    cfgs = r2_chunk_configs()
    rec = RunRecord("phase2_R2_apl_similarity", {"R2_chunks": [_cfg(c) for c in cfgs], "n_perm": R2_N_PERM,
                                                  "prereg": "docs/PREREG_phase2.md"}, root=root)
    rec.log(f"R2: {len(cfgs)} chunks of {2 * R2_PAIRS_PER_LEVEL} replicates, seeds {R2_SEEDS}")
    chunks = parallel_map(_run_e2, cfgs, workers)
    r = merge_e2_chunks(chunks, R2_LEVELS)
    res, mi, D, sim = analyse_r2(r)
    rec.save_json("metrics.json", {"R2": res})
    rec.save_json("provenance.json", r["provenance"])
    rec.save_arrays(similarity=r["similarity"], sim_idx=r["sim_idx"], blocked=r["blocked"], swapped=r["swapped"],
                    pair_id=r["pair_id"], kc_fraction=r["kc_fraction"], kc_corr=r["kc_corr"],
                    kc_jaccard=r["kc_jaccard"], pre_plus=r["pre_plus"], pre_minus=r["pre_minus"],
                    post_plus=r["post_plus"], post_minus=r["post_minus"], memory_index=mi,
                    intact_minus_blocked=D, pair_similarity=sim)
    figure_r2(r, mi, D, sim, res, rec)
    hi = res["intact_minus_blocked"][f"{max(R2_LEVELS)}_memory_index"]
    rec.log(f"R2a: intact-blocked at {max(R2_LEVELS)} = {hi['statistic']:.4f}, Holm p {hi['p_holm']:.4g} -> "
            f"{'PASS' if res['R2a_pass'] else 'FAIL'}")
    rec.log(f"R2b: slope {res['R2b_slope']['slope']:.4f}, p {res['R2b_slope']['p_permutation']:.4g} -> "
            f"{'PASS' if res['R2b_pass'] else 'FAIL'}; simulated wall-clock {r['wallclock_s']:.0f} s (summed)")
    rec.finalize()
    return rec


# ================================================================= exploratory: grid
def grid_configs() -> list:
    out = []
    for ratio in GRID_RATIOS:
        for tp in GRID_TAU_PRE:
            for tda in GRID_TAU_DA:
                out.append(X.E1Config(n_replicates=GRID_N, conditions=("paired", "backward"), reciprocal=True,
                                      seed=GRID_SEED, mb_overrides=(("A_pot", 0.02 * ratio), ("kc_trace_tau", tp),
                                                                    ("da_tau", tda))))
    return out


def run_grid(root=None, workers: int | None = None) -> RunRecord:
    cfgs = grid_configs()
    rec = RunRecord("phase2_exploratory_plasticity_grid",
                    {"cells": [_cfg(c) for c in cfgs], "A_dep": 0.02, "label": "exploratory"}, root=root)
    rec.log(f"exploratory grid: {len(cfgs)} cells x {2 * GRID_N} replicates")
    results = parallel_map(_run_e1, cfgs, workers)
    cells, arrays = [], {}
    for k, (c, r) in enumerate(zip(cfgs, results)):
        ov = dict(c.mb_overrides)
        m = X.e1_metrics(r)
        cell = {"A_pot_over_A_dep": ov["A_pot"] / 0.02, "tau_pre_ms": ov["kc_trace_tau"], "tau_da_ms": ov["da_tau"]}
        for name in ("paired", "backward"):
            cell[name] = stats.one_sample(f"{name} memory index", m[name]["memory_index"]).as_dict()
            arrays[f"cell{k:02d}_{name}_mi"] = m[name]["memory_index"]
        cells.append(cell)
    rec.save_json("metrics.json", {"exploratory": True, "cells": cells})
    rec.save_arrays(**arrays)
    figure_grid(cells, rec)
    rec.finalize()
    return rec


def figure_grid(cells, rec):
    from matplotlib.colors import TwoSlopeNorm

    fig, axs = plt.subplots(2, len(GRID_RATIOS), figsize=(12.5, 7.4))
    vmax = max(abs(c[n]["effect_size"]) for c in cells for n in ("paired", "backward") if np.isfinite(c[n]["effect_size"]))
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    im = None
    for row, name in enumerate(("paired", "backward")):
        for col, ratio in enumerate(GRID_RATIOS):
            ax = axs[row, col]
            M = np.zeros((len(GRID_TAU_PRE), len(GRID_TAU_DA)))
            P = np.zeros_like(M)
            for c in cells:
                if c["A_pot_over_A_dep"] == ratio:
                    i, j = GRID_TAU_PRE.index(c["tau_pre_ms"]), GRID_TAU_DA.index(c["tau_da_ms"])
                    M[i, j] = c[name]["effect_size"]
                    P[i, j] = c[name]["p_value"]
            im = ax.imshow(M, cmap=cmap, norm=norm, origin="lower")
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    ax.text(j, i, f"{M[i, j]:+.2f}\np={P[i, j]:.2g}", ha="center", va="center", fontsize=7.5,
                            color=INK)
            ax.set_xticks(range(len(GRID_TAU_DA)))
            ax.set_xticklabels([f"{t:.0f}" for t in GRID_TAU_DA])
            ax.set_yticks(range(len(GRID_TAU_PRE)))
            ax.set_yticklabels([f"{t:.0f}" for t in GRID_TAU_PRE])
            ax.grid(False)
            ax.set_xlabel("τ_DA (ms)")
            ax.set_ylabel("τ_pre, KC trace (ms)")
            ax.set_title(f"{name}: A_pot/A_dep = {ratio:g}")
    style.subtitle(axs[0, 0], f"EXPLORATORY. Cohen's d_z of the memory index, n = {GRID_N} pairs per cell")
    fig.colorbar(im, ax=axs, shrink=0.6, label="Cohen's d_z (memory index)")
    rec.save_figure(fig, "exploratory_plasticity_grid")
    plt.close(fig)


# ============================================================ exploratory: wiring control
def wiring_configs() -> list:
    base = dict(similarities=R2_LEVELS, apl=("intact",), n_replicates=WIRING_PAIRS_PER_LEVEL, reciprocal=True,
                seed=WIRING_SEED)
    cfgs = [X.E2Config(**base)]
    cfgs += [X.E2Config(**base, mb_overrides=(("pn_kc_shuffle_seed", s),)) for s in WIRING_SHUFFLE_SEEDS]
    return cfgs


def run_wiring(root=None, workers: int | None = None) -> RunRecord:
    cfgs = wiring_configs()
    rec = RunRecord("phase2_exploratory_wiring_control", {"networks": [_cfg(c) for c in cfgs],
                                                           "label": "exploratory"}, root=root)
    rec.log(f"exploratory wiring control: real connectome + {len(WIRING_SHUFFLE_SEEDS)} degree-preserving PN->KC shuffles")
    results = parallel_map(_run_e2, cfgs, workers)
    names = ["connectome"] + [f"shuffle_{s}" for s in WIRING_SHUFFLE_SEEDS]
    out = {"exploratory": True, "networks": {}, "shuffled_minus_real": {}}
    arrays = {}
    real = results[0]
    mi_real = e2_memory_index(real)
    for name, r in zip(names, results):
        assert np.array_equal(r["pair_id"], real["pair_id"])  # same odor pairs in every network
        mi = e2_memory_index(r)
        per = {}
        for si, s in enumerate(R2_LEVELS):
            sel = r["sim_idx"] == si
            per[str(s)] = {"kc_fraction": stats.summarize(r["kc_fraction"][sel]),
                           "kc_corr": stats.summarize(r["kc_corr"][sel]),
                           "kc_jaccard": stats.summarize(r["kc_jaccard"][sel]),
                           "memory_index": stats.one_sample(f"{name} cos {s}", mi[sel]).as_dict()}
        out["networks"][name] = per
        for k in ("kc_fraction", "kc_corr", "kc_jaccard"):
            arrays[f"{name}_{k}"] = r[k]
        arrays[f"{name}_memory_index"] = mi
    arrays["sim_idx"] = real["sim_idx"]
    arrays["similarity"] = real["similarity"]
    # pooled over the shuffles, paired with the real network on the same odor pairs
    for si, s in enumerate(R2_LEVELS):
        sel = real["sim_idx"] == si
        d_corr = np.mean([r["kc_corr"][sel] - real["kc_corr"][sel] for r in results[1:]], axis=0)
        d_mi = np.mean([e2_memory_index(r)[sel] - mi_real[sel] for r in results[1:]], axis=0)
        d_frac = np.mean([r["kc_fraction"][sel] - real["kc_fraction"][sel] for r in results[1:]], axis=0)
        out["shuffled_minus_real"][str(s)] = {
            "kc_corr": stats.one_sample(f"cos {s}: shuffled - real KC correlation", d_corr).as_dict(),
            "memory_index": stats.one_sample(f"cos {s}: shuffled - real memory index", d_mi).as_dict(),
            "kc_fraction": stats.summarize(d_frac)}
    rec.save_json("metrics.json", out)
    rec.save_arrays(**arrays)
    figure_wiring(results, names, rec)
    rec.finalize()
    return rec


def figure_wiring(results, names, rec):
    levels = np.array(R2_LEVELS)
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0))
    series_c, series_m, series_f, colors = {}, {}, {}, {}
    for k, (name, r) in enumerate(zip(names, results)):
        label = "FlyWire connectome" if k == 0 else f"shuffled PN→KC #{k}"
        mi = e2_memory_index(r)
        series_c[label] = np.array([r["kc_corr"][r["sim_idx"] == si] for si in range(len(levels))]).T
        series_m[label] = np.array([mi[r["sim_idx"] == si] for si in range(len(levels))]).T
        series_f[label] = np.array([r["kc_fraction"][r["sim_idx"] == si] for si in range(len(levels))]).T * 100
        colors[label] = BLUE if k == 0 else (ORANGE, AQUA, YELLOW)[k - 1]
    mean_ci_lines(axs[0], levels, series_f, colors=colors, xlabel="odor similarity (cosine)",
                  ylabel="KCs responding (%)", title="KC response fraction", label_ends=False)
    mean_ci_lines(axs[1], levels, series_c, colors=colors, xlabel="odor similarity (cosine)",
                  ylabel="KC response correlation", title="KC odor-pair correlation", label_ends=False)
    mean_ci_lines(axs[2], levels, series_m, colors=colors, xlabel="odor similarity (cosine)",
                  ylabel="memory index (ΔA′ − ΔA)", title="Learned discrimination (E2, APL intact)",
                  label_ends=False)
    axs[2].axhline(0, color=AXIS, lw=1)
    style.subtitle(axs[0], f"EXPLORATORY wiring control; n = {WIRING_PAIRS_PER_LEVEL} odor pairs per point")
    fig.tight_layout(w_pad=2.5)
    rec.save_figure(fig, "exploratory_wiring_control")
    plt.close(fig)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="neurofly phase2")
    ap.add_argument("what", choices=["r1", "r2", "grid", "wiring"])
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    fn = {"r1": lambda: run_r1(), "r2": lambda: run_r2(workers=a.workers),
          "grid": lambda: run_grid(workers=a.workers), "wiring": lambda: run_wiring(workers=a.workers)}[a.what]
    print(fn().dir)


if __name__ == "__main__":
    main()
