import pytest
import numpy as np
from neurofly.analysis import stats


def test_sign_flip_detects_shift_and_respects_null():
    rng = np.random.default_rng(0)
    assert stats.sign_flip_test(rng.normal(1.0, 1.0, 16)) < 0.01
    ps = [stats.sign_flip_test(rng.normal(0.0, 1.0, 12)) for _ in range(200)]
    assert 0.02 < np.mean(np.array(ps) < 0.05) < 0.1   # ~5% false positives


def test_permutation_two_sample():
    rng = np.random.default_rng(1)
    assert stats.permutation_test(rng.normal(1, 1, 20), rng.normal(0, 1, 20), n_perm=2000) < 0.05


def test_holm_monotone_and_bounded():
    adj = stats.holm([0.01, 0.04, 0.03, 0.5])
    assert adj[0] == 0.04 and all(0 <= a <= 1 for a in adj)
    assert adj[2] <= adj[1]


def test_roc_auc():
    assert stats.roc_auc([2, 3, 4], [0, 1]) == 1.0
    assert stats.roc_auc([1], [1]) == 0.5


def test_permutation_slope_test_detects_trend_and_null():
    from neurofly.analysis.stats import ols_slope, permutation_slope_test
    rng = np.random.default_rng(0)
    x = np.repeat([0.3, 0.6, 0.8, 0.9], 20)
    y = 0.5 * x + rng.normal(0, 0.1, x.size)
    s, p = permutation_slope_test(x, y, n_perm=2000)
    assert s == pytest.approx(np.polyfit(x, y, 1)[0])
    assert s == pytest.approx(ols_slope(x, y)) and p < 0.01
    _, p0 = permutation_slope_test(x, rng.normal(0, 1, x.size), n_perm=2000)
    assert p0 > 0.01
