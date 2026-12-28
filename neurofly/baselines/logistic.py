"""L2-regularised logistic regression in NumPy (Newton / IRLS), with k-fold selection of the penalty.

Used for artificial baselines (pixel classifiers, confound models) and for the
ratio-effect regression.  The intercept is never penalised.
"""
from __future__ import annotations

import numpy as np

__all__ = ["fit_logistic", "predict_proba", "LogisticL2", "cv_logistic", "logistic_wald"]


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def fit_logistic(X, y, l2: float = 1.0, max_iter: int = 100, tol: float = 1e-10):
    """Minimise -loglik + l2/2 |w|^2 over (w, b).  Returns (w, b)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, d = X.shape
    Xa = np.hstack([X, np.ones((n, 1))])
    theta = np.zeros(d + 1)
    P = np.eye(d + 1) * l2
    P[-1, -1] = 0.0
    for _ in range(max_iter):
        p = _sigmoid(Xa @ theta)
        g = Xa.T @ (p - y) + P @ theta
        W = p * (1 - p)
        H = (Xa * W[:, None]).T @ Xa + P + 1e-12 * np.eye(d + 1)
        step = np.linalg.solve(H, g)
        theta -= step
        if np.max(np.abs(step)) < tol:
            break
    return theta[:-1], float(theta[-1])


def predict_proba(X, w, b):
    return _sigmoid(np.asarray(X, float) @ w + b)


class LogisticL2:
    """Standardised features + L2 logistic regression."""

    def __init__(self, l2: float = 1.0):
        self.l2 = float(l2)

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.mu = X.mean(0)
        self.sd = X.std(0)
        self.sd[self.sd == 0] = 1.0
        self.w, self.b = fit_logistic((X - self.mu) / self.sd, y, self.l2)
        return self

    def predict_proba(self, X):
        return predict_proba((np.asarray(X, float) - self.mu) / self.sd, self.w, self.b)


def cv_logistic(X, y, grid=(1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0), k: int = 5, seed: int = 0) -> dict:
    """Choose the L2 penalty by k-fold cross-validated log-likelihood; refit on all data.

    Returns the fitted model, the chosen penalty and the cross-validated accuracy
    at that penalty."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    rng = np.random.default_rng(seed)
    folds = rng.permutation(len(y)) % k
    scores, accs = [], []
    for l2 in grid:
        ll, acc = 0.0, 0.0
        for f in range(k):
            tr, te = folds != f, folds == f
            m = LogisticL2(l2).fit(X[tr], y[tr])
            p = np.clip(m.predict_proba(X[te]), 1e-12, 1 - 1e-12)
            ll += np.sum(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p))
            acc += np.sum((p > 0.5) == (y[te] > 0.5))
        scores.append(ll)
        accs.append(acc / len(y))
    best = int(np.argmax(scores))
    return {"model": LogisticL2(grid[best]).fit(X, y), "l2": grid[best], "cv_accuracy": float(accs[best]),
            "cv_loglik": float(scores[best])}


def logistic_wald(x, y):
    """Unpenalised logistic regression of y on a single predictor x: (slope, se, two-sided Wald p)."""
    from scipy.stats import norm

    x = np.asarray(x, float)[:, None]
    w, b = fit_logistic(x, y, l2=0.0)
    p = predict_proba(x, w, b)
    Xa = np.hstack([x, np.ones_like(x)])
    H = (Xa * (p * (1 - p))[:, None]).T @ Xa
    cov = np.linalg.inv(H)
    se = float(np.sqrt(cov[0, 0]))
    z = float(w[0] / se)
    return float(w[0]), se, float(2 * norm.sf(abs(z)))
