"""Portfolio construction: mean-variance (min variance, max Sharpe, efficient frontier), risk parity,
Black-Litterman, and Ledoit-Wolf covariance shrinkage. Long-only, fully invested unless stated."""
import numpy as np
from scipy.optimize import minimize


def _solve(obj, n, bounds=(0.0, 1.0), extra=()):
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra]
    res = minimize(obj, np.full(n, 1 / n), method="SLSQP", bounds=[bounds] * n, constraints=cons,
                   options={"ftol": 1e-12, "maxiter": 1000})
    return res.x


def min_variance(cov, max_w=1.0):
    return _solve(lambda w: w @ cov @ w, len(cov), (0, max_w))


def max_sharpe(mu, cov, rf=0.0, max_w=1.0):
    return _solve(lambda w: -(w @ mu - rf) / np.sqrt(w @ cov @ w), len(cov), (0, max_w))


def efficient_frontier(mu, cov, points=40, max_w=1.0):
    lo, hi = (min_variance(cov, max_w) @ mu), mu.max() if max_w >= 1 else np.sort(mu)[::-1][:int(np.ceil(1 / max_w))].mean()
    out = []
    for target in np.linspace(lo, hi, points):
        w = _solve(lambda w: w @ cov @ w, len(cov), (0, max_w),
                   extra=[{"type": "eq", "fun": lambda w, t=target: w @ mu - t}])
        out.append((np.sqrt(w @ cov @ w), w @ mu, w))
    return out


def risk_contributions(w, cov):
    port_var = w @ cov @ w
    return w * (cov @ w) / port_var


def risk_parity(cov):
    """Equal risk contribution: every asset contributes 1/N of portfolio variance."""
    n = len(cov)
    target = np.full(n, 1 / n)
    return _solve(lambda w: ((risk_contributions(w, cov) - target) ** 2).sum() * 1e4, n, (1e-6, 1.0))


def ledoit_wolf(returns):
    """Ledoit-Wolf (2004) shrinkage of the sample covariance toward a scaled identity matrix.
    Returns (shrunk covariance, shrinkage intensity delta in [0, 1])."""
    X = returns - returns.mean(axis=0)
    t, n = X.shape
    S = X.T @ X / t
    mu = np.trace(S) / n
    F = mu * np.eye(n)
    d2 = ((S - F) ** 2).sum()
    b2 = sum(((np.outer(x, x) - S) ** 2).sum() for x in X) / t ** 2
    b2 = min(b2, d2)
    delta = b2 / d2 if d2 > 0 else 1.0
    return delta * F + (1 - delta) * S, delta


def black_litterman(cov, w_mkt, P, Q, conf, delta=2.5, tau=0.05):
    """Black-Litterman posterior expected returns.
    pi = delta * cov @ w_mkt (implied equilibrium returns); views P @ mu = Q with uncertainty
    Omega from Idzorek-style confidences (0-1): omega_k = (1/conf_k - 1) * p_k' tau cov p_k."""
    pi = delta * cov @ w_mkt
    P, Q = np.atleast_2d(P), np.asarray(Q, float)
    tc = tau * cov
    omega = np.diag([(1 / min(c, 0.999) - 1) * p @ tc @ p for p, c in zip(P, conf)])
    inv = np.linalg.inv
    post = inv(inv(tc) + P.T @ inv(omega) @ P) @ (inv(tc) @ pi + P.T @ inv(omega) @ Q)
    return pi, post
