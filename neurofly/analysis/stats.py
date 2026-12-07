"""Statistics for replicated simulation experiments.

Non-parametric by default (simulation outputs are rarely Gaussian):
bootstrap confidence intervals, sign-flip and two-sample permutation tests,
Holm-Bonferroni correction, and standardized effect sizes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats as sps

__all__ = ["bootstrap_ci", "sign_flip_test", "permutation_test", "holm", "cohens_dz", "hedges_g",
           "binomial_test", "summarize", "roc_auc", "TestResult", "ols_slope", "permutation_slope_test"]


@dataclass
class TestResult:
    name: str
    statistic: float
    p_value: float
    effect_size: float
    effect_size_name: str
    n: int
    ci_low: float
    ci_high: float
    p_holm: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def bootstrap_ci(x, stat=np.mean, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    boots = np.apply_along_axis(stat, 1, x[idx]) if stat is not np.mean else x[idx].mean(axis=1)
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def sign_flip_test(d, n_perm: int = 20000, seed: int = 0) -> float:
    """Two-sided one-sample permutation test of mean(d) = 0 by random sign flips (exact if n <= 16)."""
    d = np.asarray(d, float)
    n = len(d)
    obs = abs(d.mean())
    if n <= 16:
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    null = np.abs((signs * d).mean(axis=1))
    return float((np.sum(null >= obs - 1e-12) + (0 if n <= 16 else 1)) / (len(null) + (0 if n <= 16 else 1)))


def permutation_test(x, y, n_perm: int = 20000, seed: int = 0) -> float:
    """Two-sided two-sample permutation test of a difference in means."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    obs = abs(x.mean() - y.mean())
    pooled = np.concatenate([x, y])
    rng = np.random.default_rng(seed)
    nx = len(x)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(pooled)
        cnt += abs(p[:nx].mean() - p[nx:].mean()) >= obs - 1e-12
    return float((cnt + 1) / (n_perm + 1))


def holm(pvals) -> list[float]:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, k in enumerate(order):
        running = max(running, (m - rank) * p[k])
        adj[k] = min(1.0, running)
    return adj.tolist()


def cohens_dz(d) -> float:
    d = np.asarray(d, float)
    sd = d.std(ddof=1)
    if sd > 0:
        return float(d.mean() / sd)
    return 0.0 if d.mean() == 0 else float(np.sign(d.mean()) * np.inf)


def hedges_g(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    if sp == 0:
        return 0.0
    j = 1 - 3 / (4 * (nx + ny) - 9)
    return float(j * (x.mean() - y.mean()) / sp)


def binomial_test(k: int, n: int, p: float = 0.5) -> float:
    return float(sps.binomtest(int(k), int(n), p).pvalue)


def roc_auc(scores_pos, scores_neg) -> float:
    """P(score_pos > score_neg) + 0.5 P(tie) (Mann-Whitney AUC)."""
    a, b = np.asarray(scores_pos, float), np.asarray(scores_neg, float)
    gt = (a[:, None] > b[None, :]).mean()
    eq = (a[:, None] == b[None, :]).mean()
    return float(gt + 0.5 * eq)


def summarize(x) -> dict:
    x = np.asarray(x, float)
    lo, hi = bootstrap_ci(x)
    return {"n": int(len(x)), "mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "sem": float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0,
            "median": float(np.median(x)), "ci95": [lo, hi]}


def one_sample(name: str, d, seed: int = 0) -> TestResult:
    d = np.asarray(d, float)
    lo, hi = bootstrap_ci(d, seed=seed)
    return TestResult(name, float(d.mean()), sign_flip_test(d, seed=seed), cohens_dz(d), "Cohen's d_z",
                      len(d), lo, hi)


def two_sample(name: str, x, y, seed: int = 0) -> TestResult:
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    diffs = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(5000)]
    return TestResult(name, float(x.mean() - y.mean()), permutation_test(x, y, seed=seed), hedges_g(x, y),
                      "Hedges' g", len(x) + len(y), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975)))


def ols_slope(x, y) -> float:
    """Least-squares slope of y on x (with intercept)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xc = x - x.mean()
    return float(xc @ (y - y.mean()) / (xc @ xc))


def permutation_slope_test(x, y, n_perm: int = 20000, seed: int = 0) -> tuple[float, float]:
    """OLS slope of y on x and its two-sided permutation p-value (y permuted across units).

    Returns ``(slope, p)`` with ``p = (#{|slope_perm| >= |slope_obs|} + 1) / (n_perm + 1)``.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    xc = x - x.mean()
    denom = xc @ xc
    obs = float(xc @ (y - y.mean()) / denom)
    rng = np.random.default_rng(seed)
    perms = np.argsort(rng.random((n_perm, len(y))), axis=1)
    null = (y[perms] - y.mean()) @ xc / denom
    p = float((np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))
    return obs, p
