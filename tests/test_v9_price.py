"""Rule-level checks for the v9 price and corporate-action strategies
(docs/research/PREREGISTRATION_v9.md, section E: trials 205-207)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from experiments.provider_splits import split_events  # noqa: E402
from strategy.library.archive.price_anomalies import BettingAgainstBeta, bab_weights, fp_beta  # noqa: E402
from strategy.library.price_anomalies import LongTermReversal, SplitDrift, long_term_score  # noqa: E402
from tests.test_strategies import SMALL, make_panel  # noqa: E402


class P:
    """``n`` always-member names S00.. plus SPY (not a member) on weekdays."""
    def __init__(self, n_days=400, n_names=30, close=None):
        idx = pd.bdate_range("2005-01-03", periods=n_days)
        cols = [f"S{i:02d}" for i in range(n_names)] + ["SPY"]
        self.close = close if close is not None else pd.DataFrame(100.0, index=idx, columns=cols)
        self.volume = pd.DataFrame(1e6, index=self.close.index, columns=self.close.columns)
        self.membership = pd.DataFrame(True, index=self.close.index, columns=self.close.columns)
        self.membership["SPY"] = False


# ── 205 long_term_reversal ──────────────────────────────────────────────────

def test_long_term_score_uses_t_minus_1260_to_t_minus_252_only():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2000-01-03", periods=1400)
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (1400, 3)), axis=0)), index=idx)
    t = 1350
    s = long_term_score(close, 1260, 252).iloc[t]
    expected = -(close.iloc[t - 252] / close.iloc[t - 1260] - 1.0)
    pd.testing.assert_series_equal(s, expected, check_names=False)
    # the most recent year (momentum) does not enter the score
    bumped = close.copy()
    bumped.iloc[t - 251:t + 1] *= 3.0
    pd.testing.assert_series_equal(long_term_score(bumped, 1260, 252).iloc[t], s)
    assert long_term_score(close, 1260, 252).iloc[1259].isna().all()


def test_long_term_reversal_buys_losers_and_needs_1260_sessions():
    n_days, n = 1400, 60
    idx = pd.bdate_range("2000-01-03", periods=n_days)
    # name i drifts at a rate that rises with i: S00 is the biggest long-term loser
    drift = np.linspace(-0.001, 0.001, n)
    close = pd.DataFrame(100 * np.exp(np.outer(np.arange(n_days), drift)), index=idx,
                         columns=[f"S{i:02d}" for i in range(n)])
    # NEW is an even bigger loser but only listed from session 300: never 1260 sessions of history
    close["NEW"] = 100 * np.exp(-0.003 * np.arange(n_days))
    close.iloc[:300, close.columns.get_loc("NEW")] = np.nan
    close["SPY"] = 100.0
    panel = P(close=close)
    w = LongTermReversal().generate(panel).targets.dropna(how="all")
    live = w[w.sum(axis=1) > 0]
    assert len(live) > 0 and live.index.min() >= idx[1259]
    assert np.allclose(live.sum(axis=1), 1.0)
    assert (live["NEW"] == 0).all() and (live["SPY"] == 0).all()
    held = live.iloc[-1][live.iloc[-1] > 0]
    assert set(held.index) == {f"S{i:02d}" for i in range(6)}       # top decile of 60 = 6 losers
    assert np.allclose(held, 1 / 6)


# ── 206 bab ─────────────────────────────────────────────────────────────────

def _beta_panel(n_days=1000, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=n_days)
    m = rng.normal(0.0003, 0.01, n_days)
    betas = np.linspace(0.3, 1.8, 40)
    r = m[:, None] * betas[None, :] + rng.normal(0, 0.01, (n_days, 40))
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx,
                         columns=[f"S{i:02d}" for i in range(40)])
    close["SPY"] = 100 * np.exp(np.cumsum(m))
    return close, betas


def test_fp_beta_matches_definition_and_history_requirement():
    close, true = _beta_panel()
    beta = fp_beta(close.drop(columns="SPY"), close["SPY"])
    # 3-day sums exist from row 3, so 500 of them first at row 502
    assert beta.iloc[501].isna().all() and beta.iloc[502].notna().all()
    t = 900
    lr = np.log(close / close.shift(1))
    r3 = lr.rolling(3).sum()
    win = r3.iloc[t - 755:t + 1]
    rho = win.drop(columns="SPY").corrwith(win["SPY"])
    vol = lr.iloc[t - 251:t + 1].std()
    manual = 0.6 * rho * vol.drop("SPY") / vol["SPY"] + 0.4
    pd.testing.assert_series_equal(beta.iloc[t], manual, check_names=False, atol=1e-10)
    # close to the shrunk true beta
    assert np.allclose(beta.iloc[t].to_numpy(), 0.6 * true + 0.4, atol=0.15)


def test_bab_rank_weights_and_unit_beta_legs():
    idx = pd.bdate_range("2020-01-01", periods=1)
    b = pd.DataFrame([np.linspace(0.5, 1.4, 10)], index=idx, columns=list("ABCDEFGHIJ"))
    w, bl, bh = bab_weights(b, b.notna(), min_names=1)
    row = w.iloc[0]
    # ranks 1..10, mean 5.5: long A..E with weights 4.5..0.5 (/12.5), short F..J 0.5..4.5
    raw_l = np.array([4.5, 3.5, 2.5, 1.5, 0.5]) / 12.5
    raw_h = np.array([0.5, 1.5, 2.5, 3.5, 4.5]) / 12.5
    assert np.isclose(bl.iloc[0], raw_l @ b.iloc[0, :5]) and np.isclose(bh.iloc[0], raw_h @ b.iloc[0, 5:])
    assert np.allclose(row.iloc[:5], raw_l / bl.iloc[0]) and np.allclose(row.iloc[5:], -raw_h / bh.iloc[0])
    assert np.isclose(row.clip(lower=0) @ b.iloc[0], 1.0)           # long leg beta 1
    assert np.isclose(row.clip(upper=0) @ b.iloc[0], -1.0)          # short leg beta -1
    assert np.isclose(row.abs().sum(), 1 / bl.iloc[0] + 1 / bh.iloc[0])
    assert row.abs().sum() > 2.0                                    # beta-neutral book levers past 200%


def test_bab_book_is_beta_neutral_on_synthetic_panel():
    panel = make_panel()
    params = SMALL["bab"]
    strat = BettingAgainstBeta(**params)
    sig = strat.generate(panel)
    beta = fp_beta(panel.close, panel.close["SPY"], params["corr_window"], params["corr_min"],
                   params["vol_window"], params["vol_min"])
    rows = sig.targets.dropna(how="all")
    live = rows[rows.abs().sum(axis=1) > 0]
    assert len(live) >= 5
    assert (live["SPY"] == 0).all()
    book_beta = (live * beta.loc[live.index]).sum(axis=1)
    assert np.allclose(book_beta, 0.0, atol=1e-10)
    assert (live.gt(0).sum(axis=1) > 0).all() and (live.lt(0).sum(axis=1) > 0).all()
    assert sig.diagnostics["avg_beta_long"] < 1 < sig.diagnostics["avg_beta_short"]
    assert (live.abs().sum(axis=1) <= BettingAgainstBeta.max_gross).all()


# ── 207 split_drift ─────────────────────────────────────────────────────────

def test_split_events_map_to_next_session():
    idx = pd.bdate_range("2020-01-06", periods=10)
    raw = pd.DataFrame({"A": [0.0, 2.0], "B": [np.nan, 0.5]},
                       index=pd.DatetimeIndex(["2020-01-07", "2020-01-11"]))   # 11th is a Saturday
    ev = split_events(raw, idx, ["A", "B", "C"])
    assert ev.notna().sum().sum() == 2
    assert ev.loc["2020-01-13", "B"] == 0.5 and ev["A"].dropna().empty is False
    assert np.isnan(ev.loc["2020-01-07", "A"])                      # 0 = no split


def _held(sig):
    return sig.targets.ffill().fillna(0.0)


def test_split_drift_forward_only_and_252_session_hold():
    panel = P(n_days=700)
    idx = panel.close.index
    splits = pd.DataFrame(np.nan, index=idx, columns=panel.close.columns)
    splits.loc[idx[300], "S00"] = 2.0
    splits.loc[idx[300], "S01"] = 0.5           # reverse split: ignored
    splits.loc[idx[300], "S02"] = 1.0           # not > 1: ignored
    held = _held(SplitDrift().generate(panel, {"splits": splits}))
    assert (held["S01"] == 0).all() and (held["S02"] == 0).all()
    on = held.index[held["S00"] > 0]
    assert on[0] == idx[300] and on[-1] == idx[551] and len(on) == 252
    assert np.isclose(held.loc[idx[300], "S00"], 0.05) and np.isclose(held.loc[idx[300], "SPY"], 0.95)
    assert np.isclose(held.loc[idx[552], "SPY"], 1.0)


def test_split_drift_slot_cap_keeps_newest_and_fills_with_spy():
    panel = P(n_days=500, n_names=30)
    idx = panel.close.index
    splits = pd.DataFrame(np.nan, index=idx, columns=panel.close.columns)
    for i in range(25):                          # S00 splits first, S24 last
        splits.loc[idx[300 + i], f"S{i:02d}"] = 2.0
    splits.loc[idx[330], "S25"] = 3.0            # same day as S26 but a larger ratio
    splits.loc[idx[330], "S26"] = 1.5
    held = _held(SplitDrift().generate(panel, {"splits": splits}))
    stocks = held.drop(columns="SPY")
    assert (stocks.gt(0).sum(axis=1) <= 20).all()
    assert np.allclose(held.sum(axis=1), 1.0)
    row = held.loc[idx[324]]                     # 25 events so far: the newest 20 are S05..S24
    assert set(row[row > 0].drop("SPY", errors="ignore").index) == {f"S{i:02d}" for i in range(5, 25)}
    assert np.isclose(row["SPY"], 0.0)
    row = held.loc[idx[330]]                     # 20 slots: S25 and S26 newest, then S07..S24
    names = set(row[row > 0].drop("SPY", errors="ignore").index)
    assert {"S25", "S26"} <= names and "S06" not in names and len(names) == 20
    early = held.loc[idx[305]]                   # six names: 30% stocks, 70% SPY
    assert np.isclose(early["SPY"], 0.70) and np.allclose(early[early > 0].drop("SPY", errors="ignore"), 0.05)
