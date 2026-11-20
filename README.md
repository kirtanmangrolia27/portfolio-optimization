# Portfolio Optimization: Mean-Variance, Risk Parity, Black-Litterman, Walk-Forward Test

Asset allocation across 8 asset-class ETFs (US/intl/EM equity, long and intermediate Treasuries, gold, commodities, REITs), monthly data 2006–2026.

- **Mean-variance:** long-only efficient frontier, minimum variance, maximum Sharpe (with and without a 30% position cap), via SLSQP
- **Risk parity:** equal risk contribution weights; risk contributions reported for every portfolio
- **Ledoit-Wolf shrinkage** covariance estimator (implemented from the paper)
- **Black-Litterman:** reverse-optimized equilibrium returns from market weights, investor views with confidence levels, posterior returns and weights
- **Walk-forward out-of-sample test:** 36-month rolling estimation, quarterly rebalancing, 10bp trading costs, 2009–2026

```bash
pip install -r requirements.txt
python run.py     # writes output/portfolio_optimization.xlsx and output/frontier_and_oos.png
pytest -q         # 6 tests (closed-form min-var and tangency, equal risk contributions, BL limits, shrinkage)
```

## Results
**In sample (last 60 months):** max Sharpe piles into SPY, gold and commodities (the recent winners), and min variance is 80% intermediate Treasuries. Equal weight has 25% of its money in Treasuries but only 19% of its risk there; risk parity balances risk at 12.5% per asset.

**Black-Litterman:** starting from equilibrium and adding "EEM beats SPY by 3%" (50% confidence) and "gold earns 3% over cash" (30%) tilts the portfolio toward EM (32%) and international equity while keeping it diversified, unlike plain mean-variance.

**Out of sample (Mar 2009 – Nov 2026):**
| | CAGR | Vol | Sharpe | Max DD | Turnover/yr |
|---|---|---|---|---|---|
| 1/N | 8.2% | 9.9% | 0.64 | −19% | 0.24 |
| Min variance (LW) | 5.8% | 6.3% | 0.61 | −17% | 0.51 |
| Max Sharpe (sample) | 8.4% | 11.1% | 0.61 | −24% | 1.40 |
| Max Sharpe (BL equilibrium) | 9.5% | 9.6% | 0.79 | −21% | 0.21 |
| Risk parity | 7.1% | 8.4% | 0.63 | −19% | 0.43 |
| 60/40 | 10.4% | 8.9% | 0.93 | −21% | 0.17 |

Sample max-Sharpe trades the most (140%/yr) and still doesn't beat 1/N, which is the classic estimation-error result (DeMiguel et al. 2009). Using equilibrium returns instead of historical means (Black-Litterman) gives the best optimized result. 60/40 wins over this period because US equities had an exceptional run.
