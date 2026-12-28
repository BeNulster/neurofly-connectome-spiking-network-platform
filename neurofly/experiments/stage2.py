"""Stage 2 orchestration: numerosity pilot (pre-registered in docs/PREREG_stage2.md).

    neurofly stage2 calibrate      fit the VPN->KC scale (pathway A) and PN input gain (pathway B)
    neurofly stage2 run            T2.1 in all conditions + baselines + analyses (one run record)
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..numeracy import task as T
from ..storage import RunRecord

ROOT = Path(__file__).resolve().parents[2]
CAL_PATH = ROOT / "data" / "calibration" / "stage2_calibration.json"

# Seeds (pre-registered; never used elsewhere)
FRONTEND_SEED = 81001          # normalisation images 81001; VPN RFs 81002; PN-type RFs 81003
CALIBRATION_SEED = 82001       # calibration images
PLAN_SEED = 83001              # T2.1 stimulus plan, network noise, label shuffles
BASELINE_SEED = 84001          # training-distribution images for the confound model and data-rich baselines


def calibrate(root=None) -> RunRecord:
    sel = T.select_visual_readout()
    rec = RunRecord("stage2_calibration", {"frontend_seed": FRONTEND_SEED, "calibration_seed": CALIBRATION_SEED,
                                           "target_fraction": 0.075, "readout": sel["mbon_type"]}, root=root)
    rec.log(f"readout {sel['mbon_type']}, reinforcement {sel['dan_types']}")
    fe = T.build_frontend(140, 84, FRONTEND_SEED)
    cal = T.calibrate_stage2(fe, sel["mbon_type"], CALIBRATION_SEED, out=rec.log)
    CAL_PATH.write_text(json.dumps(asdict(cal), indent=2))
    rec.save_json("metrics.json", {"calibration": asdict(cal), "readout_selection": sel,
                                   "t22_compartments": T.compartment_candidates(), "frontend": fe.describe()})
    rec.log(json.dumps(asdict(cal)))
    rec.finalize()
    return rec


def load_calibration() -> T.Stage2Calibration:
    return T.Stage2Calibration(**json.loads(CAL_PATH.read_text()))


# ------------------------------------------------------------------ pre-registered design (do not edit)
PER_PAIR = 16
N_PAIRINGS = 4
N_TEST = 10
CONDITIONS = (("A", "trained"), ("A", "plasticity_off"), ("A", "shuffled_labels"), ("B", "trained"),
              ("B", "plasticity_off"))
RATE_MB_ETA = 0.1
PIXEL_L2_MATCHED = 1.0
BASELINE_TRAIN_PER_SET = 200       # (large, small) image pairs per numerosity pair and training set


def t21_configs(cal: T.Stage2Calibration, sel: dict) -> list:
    return [T.T21Config(pathway=pw, condition=cond, per_pair=PER_PAIR, n_pairings=N_PAIRINGS, n_test=N_TEST,
                        seed=PLAN_SEED, scale_vpn_kc=cal.scale_vpn_kc, pn_gain=cal.pn_gain,
                        readout=sel["mbon_type"], dan_types=tuple(sel["dan_types"]), frontend_seed=FRONTEND_SEED)
            for pw, cond in CONDITIONS]


def _worker(cfg):
    r = T.run_t21(cfg, log=lambda *_: None)
    return r


def baseline_training_images(seed: int) -> dict:
    """Training-distribution (large, small) image pairs per numerosity pair (for data-rich baselines)."""
    from ..sensory.visual import DotArrayGenerator
    gen = DotArrayGenerator(size=32)
    rng = np.random.default_rng(seed)
    out = {}
    for p, (a, b) in enumerate(T.PAIRS):
        n = BASELINE_TRAIN_PER_SET * len(T.TRAIN_SETS)
        modes = [m for m in T.TRAIN_SETS for _ in range(BASELINE_TRAIN_PER_SET)]
        out[p] = (T.make_images([b] * n, modes, rng, gen), T.make_images([a] * n, modes, rng, gen))
    return out


def run_baselines(plan: T.StimulusPlan, fe: T.VisualFrontEnd, cal: T.Stage2Calibration, log=print) -> dict:
    """Artificial comparison models on the replicates' own training and test images."""
    from ..baselines import LogisticL2, RateMB, cv_logistic
    from ..numeracy import analysis as A

    B, T_ = plan.batch, plan.n_test
    res = {}
    # 1. total-luminance learner, matched experience
    lum_dir = np.sign(np.mean([plan.train_rew[k].images.sum((1, 2)) - plan.train_unrew[k].images.sum((1, 2))
                               for k in range(plan.n_pairings)], axis=0))
    corr, tie = {}, {}
    for s in T.SETS:
        Ls = np.stack([plan.test_large[s][t].images.sum((1, 2)) for t in range(T_)], 1)
        Ss = np.stack([plan.test_small[s][t].images.sum((1, 2)) for t in range(T_)], 1)
        # choose the image whose luminance lies in the learned direction (brighter if rewarded images were brighter)
        score_L, score_S = -lum_dir[:, None] * Ls, -lum_dir[:, None] * Ss
        corr[s], tie[s] = A.choices_from_scores(score_L, score_S, plan.reward_larger)
    res["luminance_matched"] = {"correct": corr, "tie": tie}
    log("baseline: luminance done")
    # 2. pixel logistic regression, matched experience (the replicate's own 2 x n_pairings training images)
    corr, tie = {s: np.zeros((B, T_)) for s in T.SETS}, {s: np.zeros((B, T_), bool) for s in T.SETS}
    for b in range(B):
        X = np.concatenate([[plan.train_rew[k].images[b].ravel() for k in range(plan.n_pairings)],
                            [plan.train_unrew[k].images[b].ravel() for k in range(plan.n_pairings)]])
        y = np.r_[np.ones(plan.n_pairings), np.zeros(plan.n_pairings)]
        m = LogisticL2(PIXEL_L2_MATCHED).fit(X, y)
        for s in T.SETS:
            pL = m.predict_proba(np.stack([plan.test_large[s][t].images[b].ravel() for t in range(T_)]))
            pS = m.predict_proba(np.stack([plan.test_small[s][t].images[b].ravel() for t in range(T_)]))
            c_, t_ = A.choices_from_scores(-pL[None], -pS[None], plan.reward_larger[b:b + 1])
            corr[s][b], tie[s][b] = c_[0], t_[0]
    res["pixel_logistic_matched"] = {"correct": corr, "tie": tie}
    log("baseline: matched pixel logistic regression done")
    # 3. data-rich models trained on the training distribution (constant_dot + random)
    train = baseline_training_images(BASELINE_SEED)
    conf_models = A.train_confound_models(train, seed=BASELINE_SEED)
    pix_models = {}
    for p, (L, S) in train.items():
        X = np.concatenate([L.images.reshape(len(L.n), -1), S.images.reshape(len(S.n), -1)])
        y = np.r_[np.ones(len(L.n)), np.zeros(len(S.n))]
        pix_models[p] = cv_logistic(X, y, grid=(1e-1, 1.0, 10.0, 100.0), seed=BASELINE_SEED)
    for name, models, kind in (("confound_model", conf_models, "features"), ("pixel_logistic_data_rich", pix_models, "pixels")):
        corr = {}
        for s in T.SETS:
            c_ = np.zeros((B, T_))
            for t in range(T_):
                L, S = plan.test_large[s][t], plan.test_small[s][t]
                for p in np.unique(plan.pair_idx):
                    m = plan.pair_idx == p
                    if kind == "features":
                        ok = models[p]["model"].predict_proba(A.feature_diffs(L, S)[m]) > 0.5
                    else:
                        mod = models[p]["model"]
                        ok = mod.predict_proba(L.images[m].reshape(m.sum(), -1)) > \
                            mod.predict_proba(S.images[m].reshape(m.sum(), -1))
                    c_[m, t] = ok
            corr[s] = c_
        res[name] = {"correct": corr, "tie": {s: np.zeros((B, T_), bool) for s in T.SETS},
                     "training": {str(p): {"l2": models[p]["l2"], "cv_accuracy_training_distribution":
                                           models[p]["cv_accuracy"]} for p in models}}
    log("baseline: data-rich confound model and pixel classifier done")
    # 4. rate-based mushroom-body abstraction (k-WTA expansion, same depression rule, same choice rule)
    for name, n_units, enc in (("rate_mb_visual_size", 209, lambda im: fe.vpn.activation(fe.features(im))),
                               ("rate_mb_olfactory_size", 2386, lambda im: fe.pn_activation(im, gain=cal.pn_gain))):
        n_in = enc(plan.train_rew[0].images[:1]).shape[1]
        rm = RateMB(n_in, n_units, k_in=6, sparsity=0.075, eta=RATE_MB_ETA, seed=BASELINE_SEED)
        tests = {s: (np.stack([enc(plan.test_large[s][t].images) for t in range(T_)], 1),
                     np.stack([enc(plan.test_small[s][t].images) for t in range(T_)], 1)) for s in T.SETS}
        out = rm.train_and_test([enc(plan.train_rew[k].images) for k in range(plan.n_pairings)], tests)
        corr, tie = {}, {}
        for s in T.SETS:
            corr[s], tie[s] = A.choices_from_scores(out[s][0], out[s][1], plan.reward_larger)
        res[name] = {"correct": corr, "tie": tie, "params": rm.params}
    log("baseline: rate-based MB done")
    return res


def analyse(results: dict, baselines: dict, plan: T.StimulusPlan) -> dict:
    from ..analysis import stats
    from ..numeracy import analysis as A

    out = {"conditions": {}, "baselines": {}}
    conf_correct = baselines["confound_model"]["correct"]["constant_area"]
    for key, r in results.items():
        ch = A.network_choices(r)
        d = {"accuracy": A.accuracy_table(ch["correct"], r["pair_idx"]),
             "tie_fraction": {s: float(ch["tie"][s].mean()) for s in T.SETS},
             "readout_mean_spikes": {s: float(np.mean([r["resp"]["large"][s], r["resp"]["small"][s]])) for s in T.SETS},
             "kc_active_fraction": {s: float(np.mean([r["n_active"]["large"][s], r["n_active"]["small"][s]]) /
                                             r["n_code_kcs"]) for s in T.SETS},
             "rel_weight_change_readout": stats.summarize(r["rel_weight_change_readout"])}
        d["P2.1"] = A.p21(ch["correct"], ch["tie"], r["pair_idx"])
        d["P2.2"] = A.p22(ch["correct"], ch["tie"], r["pair_idx"])
        d["P2.3"] = A.p23(ch["correct"], conf_correct)
        if key.endswith("trained"):
            d["choice_confound_regression"] = A.choice_confound_regression(r, plan, ch)
            d["kc_code_overlap"] = {s: A.code_overlap(r, s) for s in T.SETS}
        out["conditions"][key] = d
    for name, b in baselines.items():
        out["baselines"][name] = {"accuracy": A.accuracy_table(b["correct"], plan.pair_idx),
                                  **{k: v for k, v in b.items() if k in ("training", "params")}}
    a = out["conditions"]["A_trained"]
    out["P2.1_pass"] = a["P2.1"]["P2.1_pass"]
    out["P2.2_pass"] = a["P2.2"]["P2.2_pass"]
    out["P2.3_pass"] = a["P2.3"]["P2.3_pass"]
    out["stage2_pass"] = bool(out["P2.1_pass"] and out["P2.2_pass"] and out["P2.3_pass"])
    return out


# ------------------------------------------------------------------ figures
def _labels():
    return {"A_trained": "connectome (A), trained", "A_plasticity_off": "A, plasticity off",
            "A_shuffled_labels": "A, shuffled reward", "B_trained": "artificial PN projection (B), trained",
            "B_plasticity_off": "B, plasticity off"}


def figure_stimuli(plan, results, rec):
    from ..viz import style
    from ..viz.style import INK2, SLOTS, plt
    fig = plt.figure(figsize=(13, 4.6))
    gs = fig.add_gridspec(3, 8, width_ratios=[1] * 5 + [0.3, 2.2, 2.2], hspace=0.35, wspace=0.15)
    gen_imgs = {}
    for si, sname in enumerate(T.SETS):
        for n in range(1, 6):
            ax = fig.add_subplot(gs[si, n - 1])
            # the first test image with n dots in this set (pairs with n as the larger or smaller number)
            img = None
            for t in range(plan.n_test):
                for key in ("large", "small"):
                    im = (plan.test_large if key == "large" else plan.test_small)[sname][t]
                    hit = np.flatnonzero(im.n == n)
                    if hit.size and img is None:
                        img = im.images[hit[0]]
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if si == 0:
                ax.set_title(f"{n}", loc="center", fontsize=9)
            if n == 1:
                ax.set_ylabel(sname.replace("_", " "), fontsize=8, color=INK2)
    ax = fig.add_subplot(gs[:, 6:])
    r = results["A_plasticity_off"]
    for si, sname in enumerate(T.SETS):
        x, y = [], []
        for key, nums in (("large", r["large"]), ("small", r["small"])):
            R = r["resp"][key][sname] / 0.3
            for b in range(R.shape[0]):
                x += [nums[b]] * R.shape[1]
                y += list(R[b])
        x, y = np.array(x), np.array(y)
        means = [y[x == n].mean() for n in range(1, 6)]
        ax.plot(range(1, 6), means, color=SLOTS[si], marker="o", mec="white", label=sname.replace("_", " "))
    ax.set_xlabel("number of dots")
    ax.set_ylabel("MBON05 response before learning (Hz)")
    ax.set_title("Readout response without learning (pathway A, plasticity off)")
    style.subtitle(ax, "mean over all test images; driven by the artificial front end")
    ax.set_xticks(range(1, 6))
    ax.legend(loc="upper left")
    rec.save_figure(fig, "stage2_stimuli_and_untrained_response")
    plt.close(fig)


def figure_accuracy(metrics, rec):
    from ..viz import style
    from ..viz.style import AXIS, BLUE, ORANGE, AQUA, YELLOW, MAGENTA, plt
    lab = _labels()
    cols = {"A_trained": BLUE, "A_plasticity_off": AQUA, "A_shuffled_labels": YELLOW, "B_trained": ORANGE,
            "B_plasticity_off": MAGENTA}
    pairs = sorted(T.PAIRS, key=lambda p: p[1] / p[0])
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axs[0]
    for key, d in metrics["conditions"].items():
        acc = d["accuracy"]["constant_area"]["per_pair"]
        ax.plot(range(len(pairs)), [acc[f"{a}v{b}"] for a, b in pairs], color=cols[key], marker="o", mec="white",
                label=lab[key])
    ax.axhline(0.5, color=AXIS, lw=1)
    ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels([f"{a} v {b}\n({b / a:.2g})" for a, b in pairs])
    ax.set_ylim(0, 1)
    ax.set_xlabel("trained pair (ratio)")
    ax.set_ylabel("accuracy on area-controlled test images")
    ax.set_title("T2.1  Accuracy by pair, constant total area")
    style.subtitle(ax, f"{PER_PAIR} replicates per pair x {N_TEST} held-out test trials; chance = 0.5")
    ax.legend(loc="upper left", fontsize=7)
    ax = axs[1]
    w = 0.16
    for k, (key, d) in enumerate(metrics["conditions"].items()):
        xs = np.arange(len(T.SETS)) + (k - 2) * w
        m = [d["accuracy"][s]["overall"]["mean"] for s in T.SETS]
        ci = [d["accuracy"][s]["overall"]["ci95"] for s in T.SETS]
        ax.bar(xs, m, width=w * 0.9, color=cols[key], label=lab[key], zorder=2)
        for xx, (lo, hi) in zip(xs, ci):
            ax.plot([xx, xx], [lo, hi], color="#191919", lw=1.2, zorder=3)
    ax.axhline(0.5, color=AXIS, lw=1)
    ax.set_xticks(range(len(T.SETS)))
    ax.set_xticklabels([s.replace("_", " ") for s in T.SETS])
    ax.grid(False, axis="x")
    ax.set_ylim(0, 1)
    ax.set_ylabel("accuracy (replicate mean, 95% CI)")
    ax.set_title("Accuracy by stimulus set")
    style.subtitle(ax, "training used constant-dot and random sets only")
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout(w_pad=2.5)
    rec.save_figure(fig, "stage2_accuracy")
    plt.close(fig)


def figure_baselines(metrics, rec):
    from ..viz import style
    from ..viz.style import AXIS, BLUE, MUTED, INK, plt
    names = [("A_trained", "network A (connectome), trained"), ("B_trained", "network B (artificial input), trained"),
             ("A_plasticity_off", "network A, plasticity off"), ("A_shuffled_labels", "network A, shuffled reward"),
             ("confound_model", "confound model (area, size, hull)"), ("luminance_matched", "luminance learner"),
             ("pixel_logistic_matched", "pixel logistic (same 8 images)"),
             ("pixel_logistic_data_rich", "pixel logistic (800 images per pair)"),
             ("rate_mb_visual_size", "rate MB, 209 units"), ("rate_mb_olfactory_size", "rate MB, 2386 units")]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axs[0]
    for k, (key, label) in enumerate(names):
        d = metrics["conditions"].get(key) or metrics["baselines"].get(key)
        o = d["accuracy"]["constant_area"]["overall"]
        col = BLUE if key == "A_trained" else MUTED
        ax.barh(k, o["mean"], color=col, zorder=2)
        ax.plot(o["ci95"], [k, k], color=INK, lw=1.5, zorder=3)
    ax.axvline(0.5, color=AXIS, lw=1)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([n[1] for n in names])
    ax.invert_yaxis()
    ax.grid(False, axis="y")
    ax.set_xlim(0, 1)
    ax.set_xlabel("accuracy on area-controlled test images (95% CI)")
    ax.set_title("Network vs baselines (constant total area)")
    style.subtitle(ax, "all models see the same test pairs; chance = 0.5")
    ax = axs[1]
    reg = metrics["conditions"]["A_trained"]["choice_confound_regression"]
    scopes = [s for s in ("all",) + T.SETS if "number" in reg.get(s, {})]
    w = 0.25
    for k, (m, col) in enumerate((("number", BLUE), ("non_numerical", "#f47230"), ("both", "#00b894"))):
        ax.bar(np.arange(len(scopes)) + (k - 1) * w, [reg[s][m]["cv_accuracy"] for s in scopes], width=w * 0.9,
               color=col, label={"number": "number only", "non_numerical": "area, dot size, hull",
                                 "both": "all predictors"}[m], zorder=2)
    ax.axhline(0.5, color=AXIS, lw=1)
    ax.set_xticks(range(len(scopes)))
    ax.set_xticklabels([s.replace("_", " ") for s in scopes])
    ax.grid(False, axis="x")
    ax.set_ylim(0, 1)
    ax.set_ylabel("cross-validated accuracy predicting the network's choices")
    ax.set_title("What explains network A's choices?")
    style.subtitle(ax, "logistic models of choices, 5-fold CV; non-tied trials")
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout(w_pad=2.5)
    rec.save_figure(fig, "stage2_baselines_and_confounds")
    plt.close(fig)


# ------------------------------------------------------------------ main run
def run(root=None, workers=None) -> RunRecord:
    from .parallel import parallel_map

    cal = load_calibration()
    sel = T.select_visual_readout()
    cfgs = t21_configs(cal, sel)
    keys = [f"{pw}_{cond}" for pw, cond in CONDITIONS]
    rec = RunRecord("stage2_numerosity", {
        "prereg": "docs/PREREG_stage2.md", "conditions": [asdict(c) for c in cfgs], "plan_seed": PLAN_SEED,
        "frontend_seed": FRONTEND_SEED, "baseline_seed": BASELINE_SEED, "pairs": [list(p) for p in T.PAIRS],
        "rate_mb_eta": RATE_MB_ETA, "pixel_l2_matched": PIXEL_L2_MATCHED,
        "baseline_train_per_set": BASELINE_TRAIN_PER_SET}, root=root)
    rec.log(f"T2.1: {len(cfgs)} network conditions x {cfgs[0].per_pair * len(T.PAIRS)} replicates; readout "
            f"{sel['mbon_type']}, reinforcement {sel['dan_types']}")
    results = dict(zip(keys, parallel_map(_worker, cfgs, workers)))
    rec.log("network simulations done; wall-clock (summed): " +
            ", ".join(f"{k} {r['wallclock_s']:.0f}s" for k, r in results.items()))
    plan = T.StimulusPlan(PER_PAIR, N_PAIRINGS, N_TEST, PLAN_SEED)
    fe = T.build_frontend(140, 84, FRONTEND_SEED)
    baselines = run_baselines(plan, fe, cal, log=rec.log)
    metrics = analyse(results, baselines, plan)
    metrics["readout_selection"] = sel
    metrics["t22_compartments"] = T.compartment_candidates()
    metrics["calibration"] = asdict(cal)
    metrics["frontend"] = fe.describe()
    rec.save_json("metrics.json", metrics)
    rec.save_json("provenance.json", results["A_trained"]["provenance"] + [
        {"name": "Visual front end (DoG retina, random receptive fields, p99 normalisation)", "kind": "artificial",
         "source": "", "note": json.dumps(fe.describe()), "details": {}},
        {"name": "Dot-array stimuli and reward schedule", "kind": "artificial", "source": "",
         "note": "1-5 dots on 32x32 images; constant_dot, constant_area and random sets", "details": {}},
        {"name": "Pathway B: random projection of image features onto PN types", "kind": "artificial",
         "source": "", "note": f"input gain {cal.pn_gain:.4f} (calibrated)", "details": {}},
        {"name": "Readout compartment (MBON with most VPN->KC->MBON input) and its DANs", "kind": "connectome",
         "source": "FlyWire 783", "note": f"{sel['mbon_type']} reinforced by {sel['dan_types']}", "details": {}},
        {"name": "Choice rule: lower readout response is chosen", "kind": "artificial", "source": "",
         "note": "declared before the runs", "details": {}}])
    rec.save_json("learning_log_A_trained.json", results["A_trained"]["learning_log"])
    arrays = {"pair_idx": plan.pair_idx, "reward_larger": plan.reward_larger}
    from ..numeracy import analysis as A
    for k, r in results.items():
        ch = A.network_choices(r)
        for s in T.SETS:
            arrays[f"{k}_resp_large_{s}"] = r["resp"]["large"][s]
            arrays[f"{k}_resp_small_{s}"] = r["resp"]["small"][s]
            arrays[f"{k}_correct_{s}"] = ch["correct"][s]
            arrays[f"{k}_codes_large_{s}"] = r["codes"]["large"][s]
            arrays[f"{k}_codes_small_{s}"] = r["codes"]["small"][s]
        arrays[f"{k}_rel_weight_change_readout"] = r["rel_weight_change_readout"]
    for name, b in baselines.items():
        for s in T.SETS:
            arrays[f"baseline_{name}_correct_{s}"] = b["correct"][s]
    rec.save_arrays(**arrays)
    figure_stimuli(plan, results, rec)
    figure_accuracy(metrics, rec)
    figure_baselines(metrics, rec)
    for k in ("P2.1", "P2.2", "P2.3"):
        rec.log(f"{k}: {'PASS' if metrics[k + '_pass'] else 'FAIL'}")
    rec.finalize()
    return rec


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="neurofly stage2")
    ap.add_argument("what", choices=["calibrate", "run"])
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    if a.what == "calibrate":
        print(calibrate().dir)
    else:
        print(run(workers=a.workers).dir)


if __name__ == "__main__":
    main()
