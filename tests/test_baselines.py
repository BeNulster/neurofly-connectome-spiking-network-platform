import numpy as np
import pytest

from neurofly.baselines import LogisticL2, RateMB, cv_logistic, fit_logistic, logistic_wald


def test_logistic_matches_known_solution_and_separates():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2))
    y = (X @ [2.0, -1.0] + 0.3 + rng.logistic(size=400) > 0).astype(float)
    w, b = fit_logistic(X, y, l2=0.0)
    from scipy.optimize import minimize

    def nll(t):
        z = X @ t[:2] + t[2]
        return np.sum(np.logaddexp(0, z) - y * z)
    ref = minimize(nll, np.zeros(3), method="BFGS", options={"gtol": 1e-9}).x
    assert np.allclose([*w, b], ref, atol=1e-4)
    assert w[0] > 0 > w[1]
    # gradient of the penalised objective vanishes at the optimum
    wl, bl = fit_logistic(X, y, l2=5.0)
    p = 1 / (1 + np.exp(-(X @ wl + bl)))
    assert np.allclose(X.T @ (p - y) + 5.0 * wl, 0, atol=1e-6) and abs(np.sum(p - y)) < 1e-6
    cv = cv_logistic(X, y)
    assert cv["cv_accuracy"] > 0.75
    s, se, pval = logistic_wald(X[:, 0], y)
    assert s > 0 and pval < 1e-6


def test_logistic_l2_standardises():
    X = np.array([[0.0, 100.0], [1.0, 300.0], [2.0, 100.0], [3.0, 300.0]])
    m = LogisticL2(1.0).fit(X, [0, 0, 1, 1])
    assert m.predict_proba([[3.0, 200.0]])[0] > 0.5 > m.predict_proba([[0.0, 200.0]])[0]


def test_rate_mb_depresses_paired_input_only():
    rng = np.random.default_rng(1)
    mb = RateMB(n_in=20, n_units=200, k_in=4, sparsity=0.1, eta=0.5, seed=0)
    a, b = rng.random((1, 20)), rng.random((1, 20))
    assert mb.code(a).sum() == 20
    out = mb.train_and_test([a, a], {"t": (a[:, None, :], b[:, None, :])})
    oa, ob = out["t"]
    assert oa[0, 0] == pytest.approx(20 * 0.25)        # every active unit depressed twice by 50%
    assert ob[0, 0] > oa[0, 0]
