"""Stage 2 analyses (pre-registered in docs/PREREG_stage2.md).

Conventions
-----------
* A test trial compares one large-number image and one small-number image of the
  replicate's pair, from one stimulus set.  The network chooses the image with
  the lower readout spike count; it is *correct* if that is the rewarded number.
  Equal counts are *ties*: they score 0.5 in accuracies and are excluded from
  binomial and logistic tests (sign-test convention).
* Replicate b is trained on pair ``PAIRS[pair_idx[b]]`` and rewarded on the
  larger number if ``reward_larger[b]``.
"""
from __future__ import annotations

import numpy as np

from ..analysis import stats
from ..baselines import cv_logistic, logistic_wald
from ..baselines.logistic import fit_logistic, predict_proba
from .task import IMAGE_FEATURES, PAIRS, SETS


def network_choices(r: dict) -> dict:
    """correct[s] (B, T) in {0, 0.5, 1}, tie[s] (B, T) bool, per stimulus set."""
    out = {"correct": {}, "tie": {}}
    rl = r["reward_larger"][:, None]
    for s in SETS:
        L, S = r["resp"]["large"][s], r["resp"]["small"][s]
        chose_large = L < S
        tie = L == S
        correct = np.where(tie, 0.5, np.where(rl, chose_large, ~chose_large).astype(float))
        out["correct"][s], out["tie"][s] = correct, tie
    return out


def choices_from_scores(score_large, score_small, reward_larger, lower_is_chosen: bool = True) -> tuple:
    """Generic choice scoring for baselines: returns (correct, tie)."""
    L, S = np.asarray(score_large, float), np.asarray(score_small, float)
    rl = np.asarray(reward_larger)[:, None]
    chose_large = (L < S) if lower_is_chosen else (L > S)
    tie = L == S
    correct = np.where(tie, 0.5, np.where(rl, chose_large, ~chose_large).astype(float))
    return correct, tie


def accuracy_table(correct: dict, pair_idx) -> dict:
    """Mean accuracy per pair and set, and per-replicate accuracy summaries."""
    out = {}
    for s in SETS:
        acc_rep = correct[s].mean(1)
        out[s] = {"overall": stats.summarize(acc_rep),
                  "per_pair": {f"{a}v{b}": float(acc_rep[pair_idx == p].mean()) for p, (a, b) in enumerate(PAIRS)}}
    return out


def p21(correct: dict, tie: dict, pair_idx, alpha: float = 0.05) -> dict:
    """Per pair: one-sided binomial test of accuracy > 0.5 on constant_area non-tied trials; Holm over pairs."""
    c, t = correct["constant_area"], tie["constant_area"]
    rows, ps = [], []
    for p, (a, b) in enumerate(PAIRS):
        m = pair_idx == p
        nt = ~t[m]
        k = int((c[m][nt] == 1).sum())
        n = int(nt.sum())
        from scipy.stats import binomtest
        pv = float(binomtest(k, n, 0.5, alternative="greater").pvalue) if n > 0 else 1.0
        rows.append({"pair": f"{a}v{b}", "ratio": b / a, "n_correct": k, "n_nontied": n,
                     "n_ties": int(t[m].sum()), "accuracy_with_ties": float(c[m].mean()), "p": pv})
        ps.append(pv)
    adj = stats.holm(ps)
    for r_, a_ in zip(rows, adj):
        r_["p_holm"] = a_
        r_["pass"] = bool(r_["p_holm"] < alpha)
    # robustness check (reported, not part of the rule): replicate-level sign-flip test of accuracy - 0.5
    rep_acc = c.mean(1)
    robust = stats.one_sample("constant_area replicate accuracy - 0.5", rep_acc - 0.5).as_dict()
    return {"per_pair": rows, "P2.1_pass": bool(any(r_["pass"] for r_ in rows)),
            "replicate_level_check": robust, "rule": "pass if Holm-adjusted one-sided binomial p < .05 for >= 1 pair"}


def p22(correct: dict, tie: dict, pair_idx, n_perm: int = 10000, seed: int = 0) -> dict:
    """Ratio effect on constant_area: logistic regression of correctness (non-tied trials) on log(max/min).

    p from a permutation test that permutes the pair assignment across replicates
    (respecting that trials are clustered within replicates)."""
    c, t = correct["constant_area"], tie["constant_area"]
    lr = np.log(np.array([b / a for a, b in PAIRS]))[pair_idx]           # per replicate
    B, T = c.shape
    rep = np.repeat(np.arange(B), T)
    keep = ~t.ravel()
    y = (c.ravel() == 1)[keep].astype(float)
    reps = rep[keep]
    if y.size == 0 or y.min() == y.max():
        return {"slope": float("nan"), "p_permutation": 1.0, "P2.2_pass": False, "n_trials": int(y.size),
                "note": "no variation in correctness"}
    slope, se, p_wald = logistic_wald(lr[reps], y)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for k in range(n_perm):
        lp = lr[rng.permutation(B)]
        w, _ = fit_logistic(lp[reps][:, None], y, l2=0.0, max_iter=25, tol=1e-8)
        null[k] = w[0]
    p_perm = float((np.sum(np.abs(null) >= abs(slope) - 1e-12) + 1) / (n_perm + 1))
    return {"slope": slope, "se": se, "p_wald": p_wald, "p_permutation": p_perm, "n_perm": n_perm,
            "n_trials": int(y.size), "P2.2_pass": bool(slope > 0 and p_perm < 0.05),
            "rule": "slope > 0 and two-sided permutation p < .05"}


# ------------------------------------------------------------------ confound model (P2.3)
def feature_diffs(large_imgs, small_imgs) -> np.ndarray:
    """Non-numerical feature differences (large - small) for lists of ImageSet objects -> (..., 3)."""
    return np.stack([large_imgs.features[f] - small_imgs.features[f] for f in IMAGE_FEATURES], axis=-1)


def train_confound_models(train_sets: dict, seed: int = 0) -> dict:
    """Per numerosity pair, an L2 logistic model identifying the larger-number image from non-numerical
    feature differences, trained on training-distribution images (CV-selected penalty).

    train_sets[pair] = (ImageSet large, ImageSet small), equal length, aligned."""
    models = {}
    rng = np.random.default_rng(seed)
    for p, (L, S) in train_sets.items():
        d = feature_diffs(L, S)
        flip = rng.random(len(d)) < 0.5                 # random presentation order
        X = np.where(flip[:, None], -d, d)
        y = (~flip).astype(float)                      # 1 if the first image is the larger number
        models[p] = cv_logistic(X, y, seed=seed)
    return models


def confound_choices(models: dict, plan, set_name: str = "constant_area") -> tuple:
    """Correct/tie arrays (B, T) for the confound observer on the replicate's own test trials."""
    B, T = plan.batch, plan.n_test
    correct = np.zeros((B, T))
    for t in range(T):
        L, S = plan.test_large[set_name][t], plan.test_small[set_name][t]
        d = feature_diffs(L, S)
        for p in np.unique(plan.pair_idx):
            m = plan.pair_idx == p
            prob_first_large = models[p]["model"].predict_proba(d[m])      # large presented "first"
            identified = prob_first_large > 0.5
            correct[m, t] = identified.astype(float)       # choose the image identified as the rewarded number
    return correct, np.zeros((B, T), bool)


def p23(correct_net: dict, correct_confound: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    net = correct_net["constant_area"].mean(1)
    conf = correct_confound.mean(1)
    d = net - conf
    lo, hi = stats.bootstrap_ci(d, n_boot=n_boot, seed=seed)
    return {"network_accuracy": float(net.mean()), "confound_accuracy": float(conf.mean()),
            "difference": float(d.mean()), "ci95": [lo, hi], "P2.3_pass": bool(lo > 0),
            "rule": "replicate-bootstrap 95% CI of (network - confound model) accuracy on constant_area above 0"}


def choice_confound_regression(r: dict, plan, choices: dict, seed: int = 0) -> dict:
    """Which stimulus properties explain the network's own choices?  (descriptive)

    For every non-tied test trial, image 1 is the large-number image in a random
    presentation order (fixed seed); y = 1 if the network chose image 1.  Predictors are
    differences (image 1 - image 2) of log number and of the non-numerical features,
    multiplied by the replicate's trained direction (+1 rewarded larger, -1 smaller), so
    a positive weight means "choices follow this property in the trained direction".
    Models: number only, non-numerical only (area, dot size, hull), both; 5-fold CV accuracy."""
    rng = np.random.default_rng(seed)
    rows_X, rows_y, rows_set = [], [], []
    dirn = np.where(r["reward_larger"], 1.0, -1.0)
    for s in SETS:
        for t in range(plan.n_test):
            L, S = plan.test_large[s][t], plan.test_small[s][t]
            dnum = np.log(L.n / S.n)
            dfeat = feature_diffs(L, S)
            tie = choices["tie"][s][:, t]
            chose_large = r["resp"]["large"][s][:, t] < r["resp"]["small"][s][:, t]
            flip = rng.random(len(dnum)) < 0.5
            sgn = np.where(flip, -1.0, 1.0)
            X = np.column_stack([dnum, dfeat]) * (sgn * dirn)[:, None]
            y = np.where(flip, ~chose_large, chose_large).astype(float)
            rows_X.append(X[~tie])
            rows_y.append(y[~tie])
            rows_set += [s] * int((~tie).sum())
    X, y, sets = np.vstack(rows_X), np.concatenate(rows_y), np.array(rows_set)
    out = {"n_trials": int(len(y)), "predictors": ["log number"] + list(IMAGE_FEATURES)}
    for scope in ("all",) + SETS:
        m = np.ones(len(y), bool) if scope == "all" else sets == scope
        if m.sum() < 20 or y[m].min() == y[m].max():
            out[scope] = {"n": int(m.sum()), "note": "too few trials or no variation"}
            continue
        res = {"n": int(m.sum())}
        for name, cols in (("number", [0]), ("non_numerical", [1, 2, 3]), ("both", [0, 1, 2, 3])):
            cv = cv_logistic(X[m][:, cols], y[m], seed=seed)
            res[name] = {"cv_accuracy": cv["cv_accuracy"], "l2": cv["l2"],
                         "coef_standardised": cv["model"].w.tolist()}
        out[scope] = res
    return out


# ------------------------------------------------------------------ representations
def code_overlap(r: dict, set_name: str = "constant_area") -> dict:
    """Jaccard overlap of KC codes: same number (different arrangements) vs different numbers."""
    n_kc = r["n_code_kcs"]
    L = np.unpackbits(r["codes"]["large"][set_name], axis=2)[..., :n_kc].astype(bool)   # (B, T, n)
    S = np.unpackbits(r["codes"]["small"][set_name], axis=2)[..., :n_kc].astype(bool)

    def jac(a, b):
        inter = (a & b).sum(-1)
        uni = (a | b).sum(-1)
        return np.where(uni > 0, inter / np.maximum(uni, 1), np.nan)
    T = L.shape[1]
    same, diff = [], []
    for t in range(T):
        for u in range(T):
            if t != u:
                same.append(jac(L[:, t], L[:, u]))
            diff.append(jac(L[:, t], S[:, u]))
    same = np.nanmean(np.stack(same, 1), 1)
    diff = np.nanmean(np.stack(diff, 1), 1)
    return {"same_number": stats.summarize(same[~np.isnan(same)]),
            "different_number": stats.summarize(diff[~np.isnan(diff)]),
            "same_minus_different": stats.one_sample("same - different overlap",
                                                     (same - diff)[~np.isnan(same - diff)]).as_dict(),
            "active_fraction_large": float(L.mean()), "active_fraction_small": float(S.mean())}
