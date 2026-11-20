"""Efficient frontier, risk parity, Black-Litterman, and a walk-forward out-of-sample test.   python run.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

from opt import optimize as O

ASSETS = ["SPY", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC", "VNQ"]
MKT_W = np.array([0.35, 0.15, 0.05, 0.10, 0.20, 0.05, 0.05, 0.05])   # rough global market-cap proxy for BL
RF = 0.04
cache = Path("data/monthly_prices.csv")
if not cache.exists():
    yf.download(ASSETS, start="2006-01-01", auto_adjust=True, progress=False)["Close"].resample("ME").last().to_csv(cache)
px = pd.read_csv(cache, index_col=0, parse_dates=True)[ASSETS].dropna()
R = px.pct_change().dropna()

# ---------- 1. last 5 years: frontier and the classic portfolios ----------
r5 = R.iloc[-60:]
mu, cov = r5.mean().values * 12, r5.cov().values * 12
lw_cov, shrink = O.ledoit_wolf(r5.values); lw_cov *= 12
ports = {"Equal weight (1/N)": np.full(8, 1 / 8), "Min variance": O.min_variance(cov),
         "Max Sharpe (sample μ)": O.max_sharpe(mu, cov, RF), "Max Sharpe, 30% cap": O.max_sharpe(mu, cov, RF, 0.30),
         "Risk parity": O.risk_parity(cov)}
summ = {}
for k, w in ports.items():
    vol, ret = np.sqrt(w @ cov @ w), w @ mu
    summ[k] = {**dict(zip(ASSETS, w)), "Exp. return": ret, "Vol": vol, "Sharpe": (ret - RF) / vol}
summ = pd.DataFrame(summ).T
rc = pd.DataFrame({k: O.risk_contributions(w, cov) for k, w in ports.items()}, index=ASSETS).T
print(f"Estimation window {r5.index[0].date()} to {r5.index[-1].date()} (60 months); Ledoit-Wolf shrinkage δ = {shrink:.3f}")
print("\nPortfolios (weights, in-sample stats)\n" + summ.round(3).to_string())
print("\nRisk contributions (share of portfolio variance)\n" + rc.round(3).to_string())

# ---------- 2. Black-Litterman ----------
# BL returns are EXCESS returns (over cash), so the Sharpe maximization below uses rf = 0.
P = np.array([[-1, 0, 1, 0, 0, 0, 0, 0],                   # view 1: EEM beats SPY by 3%/yr
              [0, 0, 0, 0, 0, 1, 0, 0]], float)            # view 2: gold earns 3% over cash
Q, conf = [0.03, 0.03], [0.5, 0.3]
pi, post = O.black_litterman(lw_cov, MKT_W, P, Q, conf)
w_bl = O.max_sharpe(post, lw_cov, 0.0, 0.40)
bl = pd.DataFrame({"market weight": MKT_W, "implied excess return": pi, "posterior excess return": post,
                   "BL optimal weight (40% cap)": w_bl}, index=ASSETS)
print("\nBlack-Litterman (views: EEM − SPY = +3% @50% confidence, GLD = +3% over cash @30%)\n" + bl.round(4).to_string())

# ---------- 3. walk-forward out-of-sample: 36m window, quarterly rebalance, 10bp costs ----------
def strat_weights(win):
    m, c = win.mean().values * 12, win.cov().values * 12
    lc = O.ledoit_wolf(win.values)[0] * 12
    _, post0 = O.black_litterman(lc, MKT_W, np.zeros((1, 8)) + np.eye(8)[0], [0.0], [1e-6])   # no-view BL = equilibrium
    return {"1/N": np.full(8, 1 / 8), "Min variance (Ledoit-Wolf)": O.min_variance(lc),
            "Max Sharpe (sample)": O.max_sharpe(m, c, RF), "Max Sharpe (BL equilibrium)": O.max_sharpe(post0, lc, 0.0),
            "Risk parity": O.risk_parity(lc), "60/40": np.array([0.6, 0, 0, 0, 0.4, 0, 0, 0])}

names = list(strat_weights(R.iloc[:36]).keys())
held = {n: np.zeros(8) for n in names}
oos = {n: [] for n in names}; turn = {n: 0.0 for n in names}
dates = R.index[36:]
for i, d in enumerate(dates):
    t = R.index.get_loc(d)
    if i % 3 == 0:                                     # rebalance at the start of each quarter
        new = strat_weights(R.iloc[t - 36:t])
        for n in names:
            tr = np.abs(new[n] - held[n]).sum(); turn[n] += tr
            held[n] = new[n]
            oos[n].append(-tr * 10 / 1e4)
    else:
        for n in names:
            oos[n].append(0.0)
    r = R.iloc[t].values
    for n in names:
        pr = held[n] @ r
        oos[n][-1] += pr
        held[n] = held[n] * (1 + r) / (1 + pr)
O_ = pd.DataFrame(oos, index=dates)
def st(s):
    eq = (1 + s).cumprod(); yrs = len(s) / 12
    return {"CAGR": eq.iloc[-1] ** (1 / yrs) - 1, "Vol": s.std() * np.sqrt(12),
            "Sharpe (rf 2%)": (s.mean() * 12 - 0.02) / (s.std() * np.sqrt(12)), "Max drawdown": (eq / eq.cummax() - 1).min(),
            "Annual turnover": turn[s.name] / yrs}
wf = pd.DataFrame({n: st(O_[n].rename(n)) for n in names}).T
print(f"\nWalk-forward out-of-sample {dates[0].date()} to {dates[-1].date()}\n" + wf.round(3).to_string())

with pd.ExcelWriter("output/portfolio_optimization.xlsx", engine="openpyxl") as xw:
    summ.to_excel(xw, sheet_name="Portfolios"); rc.to_excel(xw, sheet_name="Risk contributions")
    bl.to_excel(xw, sheet_name="Black-Litterman"); wf.to_excel(xw, sheet_name="Walk-forward OOS")
    O_.to_excel(xw, sheet_name="OOS monthly returns")

fr = O.efficient_frontier(mu, cov)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot([f[0] for f in fr], [f[1] for f in fr], "k-", lw=1, label="Efficient frontier (long-only)")
for k, w in ports.items():
    ax[0].scatter(np.sqrt(w @ cov @ w), w @ mu, s=30, label=k)
ax[0].scatter(np.sqrt(np.diag(cov)), mu, marker="x", c="grey")
for a, x, y in zip(ASSETS, np.sqrt(np.diag(cov)), mu):
    ax[0].annotate(a, (x, y), fontsize=7)
ax[0].set_xlabel("Volatility"); ax[0].set_ylabel("Expected return"); ax[0].legend(fontsize=6); ax[0].set_title("Last 60 months")
for n in names:
    ax[1].plot((1 + O_[n]).cumprod(), lw=1, label=n)
ax[1].set_title("Walk-forward, out of sample"); ax[1].legend(fontsize=6)
fig.tight_layout(); fig.savefig("output/frontier_and_oos.png", dpi=150)
print("\nWrote output/portfolio_optimization.xlsx and output/frontier_and_oos.png")
