# Portfolio optimization – study guide

**Mean-variance (Markowitz):** choose weights to minimize variance for a target return. The set of best portfolios is the **efficient frontier**. The **tangency (max Sharpe)** portfolio is where a line from the risk-free rate touches it.

**The big problem: estimation error.** Expected returns are very noisy. The optimizer treats them as truth and bets heavily on whatever did well recently ("error maximization"). That's why in this project sample max-Sharpe had 6x the turnover of 1/N and no better out-of-sample Sharpe.

**Fixes covered here**
- *Constraints:* long-only, position caps.
- *Shrinkage (Ledoit-Wolf):* blend the sample covariance with a simple target; more stable inverses.
- *Ignore returns:* min variance and risk parity only need the covariance, which is estimated much more reliably than means.
- *Black-Litterman:* start from returns implied by market weights (π = δΣw), then blend in your views weighted by confidence. With no views you get the market portfolio back (tested). Views move weights gradually, not to corners.

**Risk parity:** each asset contributes the same share of portfolio risk. Risk contribution of asset i = wᵢ(Σw)ᵢ / (w'Σw). Bonds get more weight because they're less volatile. Bridgewater's All Weather is the famous example (usually levered).

**Walk-forward testing:** at each rebalance, estimate only from past data, then hold the portfolio and record the next months' returns. This is the honest way to compare methods.

**Likely questions**
- *Why does 1/N often beat optimization?* No estimation error, low turnover.
- *What does the Sharpe ratio assume?* Returns roughly normal, and investors care about volatility only.
- *How would you add a view to BL?* A row in P (which assets), a value in Q (how much), a confidence (Ω).
- *What's diversification's free lunch?* Combining imperfectly correlated assets lowers volatility without proportionally lowering return.

**Limitations:** 8-ETF universe, market weights approximated, monthly data, no taxes.
