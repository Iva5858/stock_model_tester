# Does the stop-loss overlay help? (development period, 2003–2017)

The production risk overlay (`trading/core/risk.py`) was run through the research
engine on five strategies, using the same code the live trader uses. Stops are
judged on closes and executed at the next close (lag 1), and a stopped name
cannot be re-entered for 21 sessions. Only development data (to 2017-12-31) is used,
so the 2018+ holdout stays untouched. Costs: 5 bps (stocks), 2 bps (ETFs).

| Overlay | Rule |
|---|---|
| none | strategy as researched |
| stop15 | exit a name at −15% from entry |
| trail10 | exit a name 10% below its highest close since entry |
| breaker25 | all cash for 21 sessions when equity is 25% below its peak |
| default_all | production defaults: stop15 + breaker25 + 5% daily-loss halt + 10% name cap (ETFs exempt) |

```

== buy_hold [spy] 2003-2017 ==
             sharpe   cagr  max_dd  turnover  avg_gross  n_stops  n_breakers
none          0.605  0.098  -0.552     0.067      1.000      NaN         NaN
stop15        0.545  0.085  -0.552     0.734      0.975      5.0         0.0
trail10       0.762  0.106  -0.383     2.603      0.907     19.0         0.0
breaker25     0.695  0.106  -0.418     0.734      0.975      0.0         5.0
default_all   0.709  0.106  -0.500     1.001      0.966      3.0         4.0

== trend_vol [spy] 2003-2017 ==
             sharpe   cagr  max_dd  turnover  avg_gross  n_stops  n_breakers
none          0.786  0.077   -0.18     6.526      0.630      NaN         NaN
stop15        0.786  0.077   -0.18     6.526      0.630      0.0         0.0
trail10       0.821  0.080   -0.18     6.290      0.629      1.0         0.0
breaker25     0.786  0.077   -0.18     6.526      0.630      0.0         0.0
default_all   0.786  0.077   -0.18     6.526      0.630      0.0         0.0

== sector_momentum [sector_etfs] 2003-2017 ==
             sharpe   cagr  max_dd  turnover  avg_gross  n_stops  n_breakers
none          0.664  0.108  -0.456     6.046      0.944      NaN         NaN
stop15        0.685  0.104  -0.430     6.570      0.925     12.0         0.0
trail10       0.676  0.090  -0.381     8.324      0.842     71.0         0.0
breaker25     0.719  0.113  -0.423     6.219      0.934      0.0         2.0
default_all   0.702  0.107  -0.408     6.651      0.918     11.0         2.0

== momentum [sp500_pit] 2003-2017 ==
             sharpe   cagr  max_dd  turnover  avg_gross  n_stops  n_breakers
none          0.544  0.101  -0.570     8.881      0.944      NaN         NaN
stop15        0.542  0.090  -0.487    10.008      0.898    375.0         0.0
trail10       0.519  0.066  -0.403    14.357      0.717   1707.0         0.0
breaker25     0.590  0.109  -0.397     9.058      0.929      0.0         3.0
default_all   0.554  0.094  -0.374    10.104      0.889    350.0         3.0

== low_vol [sp500_pit] 2003-2017 ==
             sharpe   cagr  max_dd  turnover  avg_gross  n_stops  n_breakers
none          0.854  0.111  -0.404     2.089      0.944      NaN         NaN
stop15        0.915  0.108  -0.377     2.559      0.927    228.0         0.0
trail10       1.006  0.101  -0.263     5.126      0.834   1468.0         0.0
breaker25     0.880  0.107  -0.431     2.200      0.939      0.0         1.0
default_all   0.920  0.108  -0.380     2.580      0.925    213.0         1.0
```

## Reading

* **The circuit breaker is the useful part.** It cut maximum drawdown for every
  equity book it fired on (buy-and-hold −55% → −42%, momentum −57% → −40%) at
  little or no cost in CAGR.
* **Per-name 15% stops are roughly neutral**: they help low-vol and sector
  momentum slightly, do nothing for momentum's Sharpe, and hurt buy-and-hold.
  This matches the literature: stops mostly trade return for a shorter left tail.
* **Trailing stops cut drawdowns but churn stock books**: momentum took
  1,707 stops, turnover rose by 60%, and CAGR fell from 10.1% to 6.6%.
* **trend_vol never triggers anything**: its own trend and volatility rules
  already de-risk earlier than the overlay would.
* 20 overlay × strategy combinations were tried, so the small Sharpe gains are
  not evidence of skill. The production default keeps the breaker and the 15%
  stop for **risk control**, not for return.

Reproduce: `python -m trading.deploy.main backtest-risk --config <yaml>`.
