"""Archived: PCA statistical arbitrage.

PCA statistical arbitrage (Avellaneda & Lee 2010).

1. Each month, take the correlation matrix of the last ``pca_window`` daily
   returns of eligible stocks and keep its top ``n_factors`` eigenvectors.
   Dividing each eigenvector by the stocks' volatilities gives tradeable
   "eigenportfolios" (the first is close to the market).
2. Every day, regress each stock's last ``resid_window`` returns on the
   eigenportfolio returns. The cumulative residual X is modelled as an
   Ornstein-Uhlenbeck process, fitted as an AR(1): X[n+1] = a + b X[n] + e.
3. The s-score (X - m) / sigma_eq says how many equilibrium standard
   deviations the stock sits from its fair value relative to its factors.
   Open short above +entry, long below -entry; close as it reverts.
   Only stocks that revert fast (half-life < ``max_half_life`` days) trade.
4. Each position has a fixed size; the leftover net exposure is hedged with
   SPY so the book stays near market-neutral.

Archived strategies from ``strategy/library/stat_arb.py``.

Their 2018+ holdout Sharpe was below 0.30 in every tested configuration
(rule in docs/research/FINDINGS.md section 8). Kept registered so suites
v3-v5 stay reproducible; hidden from ``alpha list`` unless ``--all``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import BaseStrategy, StrategySignal, eligible, rebalance_mask, register_strategy


@register_strategy("pca_stat_arb")
class PCAStatArb(BaseStrategy):
    archived = True
    description = ("Avellaneda-Lee PCA stat-arb: trade mean reversion of each stock's residual against "
                   "15 eigenportfolios, using Ornstein-Uhlenbeck s-scores; SPY-hedged.")
    reference = "Avellaneda & Lee (2010) 'Statistical Arbitrage in the U.S. Equities Market', Quantitative Finance"
    defaults = {"n_factors": 15, "pca_window": 252, "resid_window": 60, "refit_freq": "M",
                "entry": 1.25, "exit_long": 0.5, "exit_short": 0.75, "max_half_life": 30,
                "position_size": 0.02, "max_gross": 1.5, "hedge": "SPY"}
    grid = {"entry": [1.0, 1.25, 1.5, 2.0], "n_factors": [5, 15, 25], "resid_window": [40, 60]}

    def generate(self, panel, inputs=None) -> StrategySignal:
        p = self.params
        r = panel.returns("cc")
        hedge = p["hedge"] if p["hedge"] in r.columns else None
        stocks = [c for c in r.columns if c != hedge]
        valid = eligible(panel, min_history=p["pca_window"])[stocks].to_numpy()
        R = r[stocks].to_numpy(dtype=float)
        dates = r.index
        n, m = R.shape
        refit = rebalance_mask(dates, p["refit_freq"]).to_numpy()
        L, k = p["resid_window"], p["n_factors"]

        state = np.zeros(m)
        W = np.full((n, m), np.nan)
        hedge_w = np.full(n, np.nan)
        Q = cols = None
        n_trading = []

        for t in range(p["pca_window"], n):
            if Q is None or refit[t]:
                win = R[t - p["pca_window"] + 1:t + 1]
                ok = valid[t] & np.isfinite(win).all(axis=0)
                if ok.sum() < 3 * k:
                    continue
                cols = np.where(ok)[0]
                X = win[:, cols]
                sd = X.std(axis=0, ddof=1)
                Z = (X - X.mean(axis=0)) / sd
                corr = Z.T @ Z / (len(Z) - 1)
                _, evecs = np.linalg.eigh(corr)
                Q = evecs[:, -k:] / sd[:, None]          # eigenportfolio weights
            win = R[t - L + 1:t + 1][:, cols]
            fin = np.isfinite(win).all(axis=0) & valid[t, cols]
            F = np.nan_to_num(win) @ Q                      # L x k factor returns
            A = np.column_stack([np.ones(L), F])
            Y = win[:, fin]
            coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
            Xc = np.cumsum(Y - A @ coef, axis=0)
            x, y = Xc[:-1], Xc[1:]
            xm, ym = x.mean(axis=0), y.mean(axis=0)
            sxx = ((x - xm) ** 2).sum(axis=0)
            b = np.where(sxx > 0, ((x - xm) * (y - ym)).sum(axis=0) / np.where(sxx > 0, sxx, 1), np.nan)
            a = ym - b * xm
            zeta = y - a - b * x
            with np.errstate(invalid="ignore", divide="ignore"):
                half_life = -np.log(2.0) / np.log(b)
                fast = (b > 0) & (b < 1) & (half_life < p["max_half_life"])
                m_eq = a / (1.0 - b)
                s_eq = np.sqrt(zeta.var(axis=0) / (1.0 - b ** 2))
                s = (Xc[-1] - m_eq) / s_eq

            s_full = np.full(m, np.nan)
            tradable = cols[fin][fast]
            s_full[tradable] = s[fast]
            has = np.isfinite(s_full)

            new = state.copy()
            new[~has] = 0.0  # lost eligibility or fit: flatten
            new[has & (state == 0) & (s_full < -p["entry"])] = 1.0
            new[has & (state == 0) & (s_full > p["entry"])] = -1.0
            new[has & (state == 1) & (s_full > -p["exit_long"])] = 0.0
            new[has & (state == -1) & (s_full < p["exit_short"])] = 0.0
            state = new

            w = state * p["position_size"]
            gross = np.abs(w).sum()
            if gross > p["max_gross"]:
                w *= p["max_gross"] / gross
            W[t] = w
            hedge_w[t] = -w.sum()
            n_trading.append(int((state != 0).sum()))

        targets = pd.DataFrame(W, index=dates, columns=stocks)
        if hedge:
            targets[hedge] = hedge_w
        targets = targets[r.columns]
        return StrategySignal(targets, diagnostics={
            "avg_open_positions": float(np.mean(n_trading)) if n_trading else 0.0})
