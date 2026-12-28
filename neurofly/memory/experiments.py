"""Stage 1 memory experiments on the connectome mushroom body.

Each function runs one batched experiment and returns raw per-replicate data.
Statistics and figures live in :mod:`neurofly.experiments.stage1`.  The
hypotheses are stated before any simulation is run (see docs/ROADMAP.md).

E1  Associative conditioning (Hige et al. 2015 / Handler et al. 2019 analog)
E2  Odor-similarity discrimination with and without APL feedback (Lin et al. 2014 analog)
E2b Generalisation gradient after training
E3  Familiarity and novelty in the alpha'3 compartment (Hattori et al. 2017 analog)
E3b Retention of familiarity under an explicit forgetting assumption
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from ..biodata.mushroom_body import MBConfig, MushroomBody
from ..memory.calibration import MBCalibration, default_calibration_path
from ..memory.protocols import Segment, TrialRunner
from ..sensory import OdorSpace, cosine_similarity


def calibrated_config(**overrides) -> MBConfig:
    cal = MBCalibration.load(default_calibration_path())
    return cal.apply(replace(MBConfig(), **overrides))


def _rows(n_cond: int, n_rep: int, cond: int) -> np.ndarray:
    m = np.zeros(n_cond * n_rep, bool)
    m[cond * n_rep:(cond + 1) * n_rep] = True
    return m


def reciprocal_swap_mask(n_pairs: int, reciprocal: bool) -> np.ndarray:
    """Which odor pairs have their roles swapped in a reciprocal design (every second pair).

    Alternation (rather than "second half") keeps the design balanced within any prefix of
    pairs, so chunked runs stay balanced too.
    """
    m = np.zeros(n_pairs, bool)
    if reciprocal:
        m[1::2] = True
    return m


def _tile(x: np.ndarray, n_cond: int) -> np.ndarray:
    """Repeat per-replicate odors (n_rep, n_types) for every condition block."""
    return np.tile(x, (n_cond, 1))


# =============================================================== E1 ===
@dataclass
class E1Config:
    n_replicates: int = 16
    n_train: int = 3
    test_reps: int = 2
    odor_ms: float = 500.0
    us_onset_ms: float = 200.0
    us_ms: float = 300.0
    gap_ms: float = 100.0
    test_ms: float = 300.0
    dan_rate_hz: float = 30.0
    dan_types: tuple = ("PPL101",)
    readout: tuple = ("MBON11",)
    conditions: tuple = ("paired", "backward", "unpaired", "odor_only", "no_plasticity")
    seed: int = 2026
    reciprocal: bool = False      # if True, every second odor pair swaps the CS+ / CS- roles
    mb_overrides: tuple = ()      # ((MBConfig field, value), ...) e.g. plasticity parameters for robustness sweeps


def run_e1(c: E1Config = E1Config(), log=print) -> dict:
    n_cond, n_rep = len(c.conditions), c.n_replicates
    B = n_cond * n_rep
    mb = MushroomBody(calibrated_config(batch=B, seed=c.seed, **dict(c.mb_overrides)))
    tr = TrialRunner(mb)
    rng = np.random.default_rng(c.seed)
    space = OdorSpace(mb.n_pn_types)
    odor1, odor2 = space.random(rng, n_rep), space.random(rng, n_rep)
    swapped = reciprocal_swap_mask(n_rep, c.reciprocal)
    csp_r = np.where(swapped[:, None], odor2, odor1)
    csm_r = np.where(swapped[:, None], odor1, odor2)
    csp, csm = _tile(csp_r, n_cond), _tile(csm_r, n_cond)
    zero = np.zeros_like(csp)
    cond_ix = {name: k for k, name in enumerate(c.conditions)}

    def mask(*names):  # replicate rows belonging to any of the named conditions (all False if none present)
        rows = [_rows(n_cond, n_rep, cond_ix[n]) for n in names if n in cond_ix]
        return np.any(rows, axis=0) if rows else np.zeros(B, bool)
    if "no_plasticity" in cond_ix:
        mb.rule.set_enabled(~_rows(n_cond, n_rep, cond_ix["no_plasticity"]))
    ro = mb.mbon_index(c.readout)

    def test_block(tag):
        plus, minus, kc_plus = [], [], []
        for r in range(c.test_reps):
            o = tr.test(csp, c.test_ms)
            plus.append(o["mbon"][:, ro].sum(1))
            kc_plus.append(o["kc"])
            minus.append(tr.test(csm, c.test_ms)["mbon"][:, ro].sum(1))
        return np.array(plus).T, np.array(minus).T, np.mean(kc_plus, axis=0)

    pre_p, pre_m, kc_resp = test_block("pre")
    log(f"E1 pre-test: CS+ {pre_p.mean():.1f}, CS- {pre_m.mean():.1f} spikes")
    w0 = mb.proj["KC->MBON"].w.copy()
    da_paired = tr.dan_rates(c.dan_types, c.dan_rate_hz, mask("paired", "no_plasticity"))
    da_backward = tr.dan_rates(c.dan_types, c.dan_rate_hz, mask("backward"))
    da_unpaired = tr.dan_rates(c.dan_types, c.dan_rate_hz, mask("unpaired"))
    for k in range(c.n_train):
        tr.run([Segment(c.us_ms, zero, da_backward), Segment(c.gap_ms, zero),
                Segment(c.us_onset_ms, csp), Segment(c.odor_ms - c.us_onset_ms, csp, da_paired)],
               label=f"train {k + 1}: CS+ trial")
        tr.run([Segment(c.odor_ms, csm)], label=f"train {k + 1}: CS- trial")
        tr.run([Segment(c.us_ms, zero, da_unpaired)], label=f"train {k + 1}: dopamine-only trial")
    post_p, post_m, _ = test_block("post")
    log(f"E1 post-test: CS+ {post_p.mean():.1f}, CS- {post_m.mean():.1f} spikes")
    pr = mb.proj["KC->MBON"]
    on_ro = np.isin(pr.post_idx, ro)
    w1 = pr.w.copy()
    kc_active = kc_resp > 0  # (B, n_KC) responded to CS+ in the pre-test
    rel_w_active, rel_w_silent = [], []
    for b in range(B):
        syn = np.flatnonzero(on_ro)
        act = kc_active[b, pr.pre_idx[syn]]
        rw = w1[b, syn] / w0[b, syn] - 1.0
        rel_w_active.append(rw[act].mean() if act.any() else np.nan)
        rel_w_silent.append(rw[~act].mean())
    return {"config": c, "conditions": list(c.conditions), "n_rep": n_rep,
            "pre_plus": pre_p, "pre_minus": pre_m, "post_plus": post_p, "post_minus": post_m,
            "rel_w_csplus_kcs": np.array(rel_w_active), "rel_w_other_kcs": np.array(rel_w_silent),
            "odor_cosine": np.array([cosine_similarity(a, b) for a, b in zip(csp_r, csm_r)]),
            "swapped": np.tile(swapped, n_cond), "pair_id": np.tile(np.arange(n_rep), n_cond),
            "odors_csplus": csp_r, "odors_csminus": csm_r,
            "learning_log": mb.net.learning_log, "provenance": mb.ledger.as_list(),
            "network_summary": mb.net.summary(), "wallclock_s": mb.net.wallclock}


def e1_metrics(r: dict) -> dict:
    """Per-replicate memory index and choice performance."""
    pre_p, pre_m = r["pre_plus"].mean(1), r["pre_minus"].mean(1)
    post_p, post_m = r["post_plus"].mean(1), r["post_minus"].mean(1)
    d_plus = post_p / np.maximum(pre_p, 1e-9) - 1.0
    d_minus = post_m / np.maximum(pre_m, 1e-9) - 1.0
    mi = d_minus - d_plus

    def choice(p, m):  # fraction of test pairings in which CS+ evokes less MBON activity (avoid CS+)
        lt = (p[:, :, None] < m[:, None, :]).mean(axis=(1, 2))
        eq = (p[:, :, None] == m[:, None, :]).mean(axis=(1, 2))
        return lt + 0.5 * eq
    pi_pre = 2 * choice(r["pre_plus"], r["pre_minus"]) - 1
    pi_post = 2 * choice(r["post_plus"], r["post_minus"]) - 1
    out = {}
    n = r["n_rep"]
    for k, name in enumerate(r["conditions"]):
        s = slice(k * n, (k + 1) * n)
        out[name] = {"memory_index": mi[s], "rel_change_csplus": d_plus[s], "rel_change_csminus": d_minus[s],
                     "pi_pre": pi_pre[s], "pi_post": pi_post[s], "delta_pi": pi_post[s] - pi_pre[s],
                     "rel_w_csplus_kcs": r["rel_w_csplus_kcs"][s], "rel_w_other_kcs": r["rel_w_other_kcs"][s]}
    return out


# =============================================================== E2 ===
@dataclass
class E2Config:
    similarities: tuple = (0.3, 0.6, 0.8, 0.9)
    apl: tuple = ("intact", "blocked")
    n_replicates: int = 8
    n_train: int = 3
    test_reps: int = 2
    odor_ms: float = 500.0
    us_onset_ms: float = 200.0
    test_ms: float = 300.0
    dan_rate_hz: float = 30.0
    dan_types: tuple = ("PPL101",)
    readout: tuple = ("MBON11",)
    seed: int = 7
    reciprocal: bool = False      # if True, every second odor pair trains A'+ / A- instead of A+ / A'-
    mb_overrides: tuple = ()      # ((MBConfig field, value), ...) e.g. pn_kc_shuffle_seed for the wiring control


def run_e2(c: E2Config = E2Config(), log=print) -> dict:
    n_s, n_a, n_rep = len(c.similarities), len(c.apl), c.n_replicates
    B = n_s * n_a * n_rep
    mb = MushroomBody(calibrated_config(batch=B, seed=c.seed, **dict(c.mb_overrides)))
    tr = TrialRunner(mb)
    rng = np.random.default_rng(c.seed)
    space = OdorSpace(mb.n_pn_types)
    # layout: b = (a * n_s + s) * n_rep + k ; odor pair (s, k) shared across APL conditions
    A = np.zeros((B, mb.n_pn_types))
    Ap = np.zeros_like(A)
    sim = np.zeros(B)
    sim_idx = np.zeros(B, int)
    apl_idx = np.zeros(B, int)
    pairs = {}
    swapped_pair = reciprocal_swap_mask(n_rep, c.reciprocal)
    for si, target in enumerate(c.similarities):
        for k in range(n_rep):
            a_, ap_ = space.similar_pair(rng, target)
            pairs[si, k] = (ap_, a_) if swapped_pair[k] else (a_, ap_)
    swapped = np.zeros(B, bool)
    pair_id = np.zeros(B, int)
    for ai in range(n_a):
        for si in range(n_s):
            for k in range(n_rep):
                b = (ai * n_s + si) * n_rep + k
                A[b], Ap[b] = pairs[si, k]
                sim[b] = cosine_similarity(A[b], Ap[b])
                sim_idx[b], apl_idx[b] = si, ai
                swapped[b], pair_id[b] = swapped_pair[k], si * n_rep + k
    blocked = np.array([c.apl[a] == "blocked" for a in apl_idx])
    mb.proj["APL->KC"].set_gain(np.where(blocked, 0.0, 1.0))
    ro = mb.mbon_index(c.readout)

    o1, o2 = tr.test(A, c.test_ms), tr.test(Ap, c.test_ms)
    kcA, kcAp = o1["kc"], o2["kc"]
    kc_frac = 0.5 * ((kcA > 0).mean(1) + (kcAp > 0).mean(1))
    kc_corr = np.array([np.corrcoef(kcA[b], kcAp[b])[0, 1] if kcA[b].std() > 0 and kcAp[b].std() > 0 else np.nan
                        for b in range(B)])
    resp_A, resp_Ap = kcA > 0, kcAp > 0
    jacc = (resp_A & resp_Ap).sum(1) / np.maximum((resp_A | resp_Ap).sum(1), 1)

    def mbon_test():
        p = np.array([tr.test(A, c.test_ms)["mbon"][:, ro].sum(1) for _ in range(c.test_reps)]).T
        m = np.array([tr.test(Ap, c.test_ms)["mbon"][:, ro].sum(1) for _ in range(c.test_reps)]).T
        return p, m
    pre_p, pre_m = mbon_test()
    da = tr.dan_rates(c.dan_types, c.dan_rate_hz)
    for k in range(c.n_train):
        tr.run([Segment(c.us_onset_ms, A), Segment(c.odor_ms - c.us_onset_ms, A, da)], label=f"train {k + 1}: A+")
        tr.run([Segment(c.odor_ms, Ap)], label=f"train {k + 1}: A'-")
    post_p, post_m = mbon_test()
    log(f"E2 done: KC fraction intact {kc_frac[~blocked].mean():.3f}, blocked {kc_frac[blocked].mean():.3f}")
    return {"config": c, "similarity": sim, "sim_idx": sim_idx, "apl_idx": apl_idx, "blocked": blocked,
            "swapped": swapped, "pair_id": pair_id, "odors_plus": A, "odors_minus": Ap, "kc_fraction": kc_frac, "kc_corr": kc_corr, "kc_jaccard": jacc,
            "pre_plus": pre_p, "pre_minus": pre_m, "post_plus": post_p, "post_minus": post_m,
            "provenance": mb.ledger.as_list(), "learning_log": mb.net.learning_log, "wallclock_s": mb.net.wallclock}


# ============================================================== E2b ===
@dataclass
class E2bConfig:
    morph_alphas: tuple = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    apl: tuple = ("intact", "blocked")
    n_replicates: int = 12
    n_train: int = 3
    odor_ms: float = 500.0
    us_onset_ms: float = 200.0
    test_ms: float = 300.0
    dan_rate_hz: float = 30.0
    dan_types: tuple = ("PPL101",)
    readout: tuple = ("MBON11",)
    seed: int = 99


def run_e2b(c: E2bConfig = E2bConfig(), log=print) -> dict:
    n_a, n_rep = len(c.apl), c.n_replicates
    B = n_a * n_rep
    mb = MushroomBody(calibrated_config(batch=B, seed=c.seed))
    tr = TrialRunner(mb)
    rng = np.random.default_rng(c.seed)
    space = OdorSpace(mb.n_pn_types)
    A_r, Z_r = space.random(rng, n_rep), space.random(rng, n_rep)
    A, Z = _tile(A_r, n_a), _tile(Z_r, n_a)
    blocked = np.repeat([a == "blocked" for a in c.apl], n_rep)
    mb.proj["APL->KC"].set_gain(np.where(blocked, 0.0, 1.0))
    ro = mb.mbon_index(c.readout)
    morphs = [OdorSpace.morph(A, Z, a) for a in c.morph_alphas]
    sim = np.array([[cosine_similarity(A[b], m[b]) for m in morphs] for b in range(B)])
    pre = np.array([tr.test(m, c.test_ms)["mbon"][:, ro].sum(1) for m in morphs]).T
    da = tr.dan_rates(c.dan_types, c.dan_rate_hz)
    for k in range(c.n_train):
        tr.run([Segment(c.us_onset_ms, A), Segment(c.odor_ms - c.us_onset_ms, A, da)], label=f"train {k + 1}: A+")
    post = np.array([tr.test(m, c.test_ms)["mbon"][:, ro].sum(1) for m in morphs]).T
    log("E2b done")
    return {"config": c, "similarity": sim, "blocked": blocked, "pre": pre, "post": post,
            "provenance": mb.ledger.as_list(), "wallclock_s": mb.net.wallclock}


# =============================================================== E3 ===
@dataclass
class E3Config:
    n_replicates: int = 16
    n_exposures: int = 8
    odor_ms: float = 500.0
    da_onset_ms: float = 100.0
    dan_rate_hz: float = 20.0
    dan_types: tuple = ("PPL104",)
    readout: tuple = ("MBON16", "MBON17")
    conditions: tuple = ("dopamine", "no_dopamine", "no_plasticity")
    similar_cosine: float = 0.8
    n_novel: int = 3
    test_ms: float = 300.0
    seed: int = 314
    recovery_tau_ms: Optional[float] = None
    retention_delays_s: tuple = ()


def run_e3(c: E3Config = E3Config(), log=print) -> dict:
    n_cond, n_rep = len(c.conditions), c.n_replicates
    B = n_cond * n_rep
    mb = MushroomBody(calibrated_config(batch=B, seed=c.seed, recovery_tau=c.recovery_tau_ms))
    tr = TrialRunner(mb)
    rng = np.random.default_rng(c.seed)
    space = OdorSpace(mb.n_pn_types)
    F_r = np.zeros((n_rep, mb.n_pn_types))
    Fs_r = np.zeros_like(F_r)
    for k in range(n_rep):
        F_r[k], Fs_r[k] = space.similar_pair(rng, c.similar_cosine)
    N_r = [space.random(rng, n_rep) for _ in range(c.n_novel)]
    F, Fs, N = _tile(F_r, n_cond), _tile(Fs_r, n_cond), [_tile(x, n_cond) for x in N_r]
    cond_ix = {name: k for k, name in enumerate(c.conditions)}
    da_rows = np.zeros(B, bool)
    for name in ("dopamine", "no_plasticity"):
        if name in cond_ix:
            da_rows |= _rows(n_cond, n_rep, cond_ix[name])
    if "no_plasticity" in cond_ix:
        mb.rule.set_enabled(~_rows(n_cond, n_rep, cond_ix["no_plasticity"]))
    ro = mb.mbon_index(c.readout)
    da = tr.dan_rates(c.dan_types, c.dan_rate_hz, da_rows)

    def test_set():
        names = ["familiar", "similar"] + [f"novel{k + 1}" for k in range(c.n_novel)]
        odors = [F, Fs] + N
        return {n: tr.test(o, c.test_ms)["mbon"][:, ro].sum(1) for n, o in zip(names, odors)}

    pre = test_set()
    exposure = []
    for k in range(c.n_exposures):
        out = tr.run([Segment(c.da_onset_ms, F, None, record=True),
                      Segment(c.odor_ms - c.da_onset_ms, F, da, record=True)], label=f"exposure {k + 1}")
        exposure.append(out["mbon"][:, ro].sum(1))
    post = test_set()
    retention = {}
    t_prev = 0.0
    for d in c.retention_delays_s:
        mb.net.elapse((d - t_prev) * 1000.0)
        t_prev = d
        retention[d] = test_set()
    log(f"E3 done (recovery tau {c.recovery_tau_ms})")
    return {"config": c, "conditions": list(c.conditions), "n_rep": n_rep, "pre": pre, "post": post,
            "exposure": np.array(exposure).T, "retention": retention,
            "similar_cosine": np.array([cosine_similarity(a, b) for a, b in zip(F_r, Fs_r)]),
            "provenance": mb.ledger.as_list(), "learning_log": mb.net.learning_log, "wallclock_s": mb.net.wallclock}
