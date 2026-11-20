import numpy as np
from opt import optimize as O

COV = np.array([[0.04, 0.006, 0.002], [0.006, 0.09, 0.01], [0.002, 0.01, 0.0225]])
MU = np.array([0.07, 0.10, 0.05])


def test_min_variance_matches_closed_form():
    inv = np.linalg.inv(COV); w_star = inv @ np.ones(3) / (np.ones(3) @ inv @ np.ones(3))
    assert np.all(w_star > 0) and np.allclose(O.min_variance(COV), w_star, atol=1e-5)


def test_max_sharpe_matches_tangency():
    inv = np.linalg.inv(COV); w_t = inv @ (MU - 0.02); w_t /= w_t.sum()
    assert np.all(w_t > 0) and np.allclose(O.max_sharpe(MU, COV, 0.02), w_t, atol=1e-4)


def test_risk_parity_equal_contributions():
    rc = O.risk_contributions(O.risk_parity(COV), COV)
    assert np.allclose(rc, 1 / 3, atol=1e-4) and abs(rc.sum() - 1) < 1e-12


def test_black_litterman_no_confidence_returns_equilibrium():
    w = np.array([0.5, 0.3, 0.2])
    pi, post = O.black_litterman(COV, w, np.array([[1, 0, 0]]), [0.5], [1e-9])
    assert np.allclose(post, pi, atol=1e-6)
    assert np.allclose(O.max_sharpe(pi, COV, 0.0), w, atol=1e-3)     # equilibrium returns imply market weights


def test_black_litterman_full_confidence_hits_view():
    pi, post = O.black_litterman(COV, np.array([0.5, 0.3, 0.2]), np.array([[1, -1, 0]]), [0.05], [0.999])
    assert abs((post[0] - post[1]) - 0.05) < 2e-3


def test_ledoit_wolf_shrinkage_bounds():
    X = np.random.default_rng(0).standard_normal((40, 10))
    S, d = O.ledoit_wolf(X)
    assert 0 <= d <= 1 and np.all(np.linalg.eigvalsh(S) > 0)
