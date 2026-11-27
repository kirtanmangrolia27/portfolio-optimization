# Portfolio Optimization: Mean-Variance, Risk Parity, Black-Litterman, Walk-Forward Test

Asset allocation across 8 asset-class ETFs (US, international and EM equity, long and intermediate Treasuries, gold, commodities, REITs) using monthly data from 2006 to 2026. The project compares classic optimizers in sample and then in an out-of-sample walk-forward test.

## Why it matters
Every asset manager, pension, endowment and wealth platform has to decide how to split money across asset classes. Markowitz optimization is the textbook answer, but in practice it is unstable because expected returns are hard to estimate. This project shows that problem with real data and tests the standard fixes: shrinkage covariance, risk parity and Black-Litterman. It judges each one out of sample, net of trading costs.

## Key results (run on 2026-11-27)
**In sample (60 months to Nov 2026, Ledoit-Wolf shrinkage δ = 0.096):**
- Max Sharpe using sample means puts 42% in gold, 29% in commodities and 29% in SPY, chasing the recent winners. Min variance is 80% intermediate Treasuries.
- Equal weight puts 25% of its money in Treasuries, but they supply only 19% of its risk. Risk parity balances risk at 12.5% per asset.
- **Black-Litterman** starts from market-equilibrium returns and adds two views: "EEM beats SPY by 3%" (50% confidence) and "gold earns 3% over cash" (30% confidence). The result tilts toward EM (32%) and international equity (15%) while staying diversified across all 8 assets.

**Walk-forward out of sample (Mar 2009 – Nov 2026; 36-month rolling estimation, quarterly rebalancing, 10bp costs):**

| | CAGR | Vol | Sharpe (rf 2%) | Max drawdown | Turnover / yr |
|---|---|---|---|---|---|
| 1/N | 8.2% | 9.9% | 0.64 | −18.9% | 0.24 |
| Min variance (Ledoit-Wolf) | 5.8% | 6.3% | 0.61 | −16.5% | 0.51 |
| Max Sharpe (sample means) | 8.4% | 11.1% | 0.61 | −24.2% | 1.40 |
| Max Sharpe (BL equilibrium) | 9.5% | 9.6% | 0.79 | −21.4% | 0.21 |
| Risk parity | 7.1% | 8.4% | 0.63 | −18.7% | 0.43 |
| 60/40 | 10.4% | 8.9% | 0.93 | −20.7% | 0.17 |

- Sample max-Sharpe trades the most (140% a year) and still doesn't beat 1/N. This is the classic estimation-error result (DeMiguel, Garlappi & Uppal, 2009).
- Using equilibrium returns instead of historical means (Black-Litterman) gives the best optimized portfolio: Sharpe 0.79 with the lowest turnover.
- 60/40 wins over this period because US equities had an exceptional run.

![Efficient frontier and walk-forward growth](output/frontier_and_oos.png)

## Methodology
- **Data:** monthly adjusted closes from Yahoo Finance via `yfinance` (SPY, EFA, EEM, TLT, IEF, GLD, DBC, VNQ).
- **Mean-variance:** long-only efficient frontier, minimum variance and maximum Sharpe (with and without a 30% position cap), solved with SciPy SLSQP.
- **Risk parity:** weights where each asset contributes an equal share of portfolio variance.
- **Ledoit-Wolf shrinkage:** shrinks the sample covariance toward a structured target, with the intensity δ estimated from the data (implemented from the paper).
- **Black-Litterman:** reverse optimization gives implied equilibrium returns π = λΣw_mkt. Views (P, Q) with confidence-scaled uncertainty Ω are combined into posterior returns, which are then optimized with a 40% cap.
- **Walk-forward test:** at each quarter-end, estimate on the trailing 36 months, rebalance, then hold. Trading costs are charged on turnover.

## Project structure
```
run.py              in-sample portfolios, risk contributions, Black-Litterman, walk-forward test, outputs
opt/optimize.py     frontier, min-var, max Sharpe, risk parity, Ledoit-Wolf, Black-Litterman
tests/test_opt.py   6 tests (closed-form min-var and tangency, equal risk contributions, BL limits, shrinkage)
output/             portfolio_optimization.xlsx and frontier_and_oos.png
```

## How to run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py     # writes output/portfolio_optimization.xlsx and output/frontier_and_oos.png
pytest -q         # 6 tests
```

## Tech stack
Python 3.11+, NumPy, SciPy (SLSQP), pandas, yfinance, matplotlib, openpyxl.

## Limitations and next steps
- 8 ETFs and one 17-year out-of-sample period. The conclusions depend on the regime (strong US equities, falling then rising rates).
- The market weights used for Black-Litterman are fixed assumptions, not measured market caps.
- Next steps: hierarchical risk parity, CVaR optimization, and a block bootstrap to put confidence intervals around the Sharpe ratios.
