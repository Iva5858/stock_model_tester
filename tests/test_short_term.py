"""v7 short-term strategies: vol_reversal events and news_movers buckets/holds."""
import numpy as np
import pandas as pd
import pytest

from data.news_briefs import briefs_frame, normalise
from strategy.library.short_term import NewsMovers, VolReversal, big_moves


def _panel(n=320, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-01", periods=n)
    names = [f"S{i}" for i in range(20)]
    vols = np.linspace(0.005, 0.03, 20)
    rets = rng.normal(0, 1, (n, 20)) * vols
    close = pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=names)
    close["SPY"] = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    close.iloc[300, 19] = close.iloc[299, 19] * 0.85          # a sharp drop in the most volatile name
    close.iloc[301:, 19] = close.iloc[300, 19]
    mem = pd.DataFrame(True, index=idx, columns=close.columns)
    mem["SPY"] = False

    class P:
        pass
    p = P()
    p.close, p.open, p.volume, p.membership = close, close, close * 0 + 1e6, mem
    p.sectors = {c: "X" for c in close.columns}
    p.rf_daily = None
    return p


def test_big_moves_only_volatile_and_large():
    p = _panel()
    ok = p.membership & p.close.notna()
    z, sigma = big_moves(p.close, ok)
    d = p.close.index[300]
    assert pd.notna(z.at[d, "S19"]) and z.at[d, "S19"] < -2.5
    low_vol_hits = z[["S0", "S1", "S2"]].notna().sum().sum()
    assert low_vol_hits == 0                                   # calm names never qualify


def test_vol_reversal_buys_drop_and_holds_five_sessions():
    p = _panel()
    sig = VolReversal().generate(p)
    t = sig.targets.ffill()
    idx = p.close.index
    assert t.at[idx[300], "S19"] == pytest.approx(0.05)        # decided at the drop's close
    assert t.at[idx[304], "S19"] == pytest.approx(0.05)
    assert t.at[idx[305], "S19"] == 0                          # 5 sessions later: gone
    assert (t.dropna(how="all").sum(axis=1) <= 1 + 1e-9).all()
    assert t.at[idx[300], "SPY"] == pytest.approx(1 - t.loc[idx[300]].drop("SPY").sum())


def _brief(date, hour, movers, stand_down=False):
    raw = {"market": {"risk_score": 0, "confidence": 0, "stand_down": stand_down, "summary": ""},
           "movers": [{"ticker": m[0], "news_driven": m[2], "fundamental": m[2], "category": "earnings",
                       "expected": m[3], "note": ""} for m in movers]}
    given = [{"ticker": m[0], "move": m[1], "sigma": 0.02} for m in movers]
    return normalise(raw, date=date, kind="morning", generated_at=f"{date}T{hour}:00",
                     model="m", movers_input=given)


def test_normalise_keeps_only_supplied_movers_and_our_move():
    b = _brief("2025-12-10", "06:05", [("S1", -0.08, False, "reversal")])
    raw = {"movers": [{"ticker": "S1", "fundamental": False, "expected": "reversal"},
                      {"ticker": "ZZZ", "fundamental": True, "expected": "drift"}]}
    n = normalise(raw, date="d", kind="morning", generated_at="2025-12-10T06:00:00", model="m",
                  movers_input=[{"ticker": "S1", "move": -0.08}])
    assert [m["ticker"] for m in n["movers"]] == ["S1"] and n["movers"][0]["move"] == -0.08
    assert b["movers"][0]["fundamental"] is False


def test_news_movers_buckets_and_holds():
    p = _panel()
    idx = p.close.index
    day = idx[305]
    briefs = [_brief(str(day.date()), "06:05", [("S1", -0.08, False, "reversal"),   # no-news drop: buy
                                                 ("S2", -0.09, True, "drift"),      # fundamental drop: skip
                                                 ("S3", 0.10, True, "drift"),       # news jump: drift buy
                                                 ("S4", 0.07, False, "reversal")])]  # no-news jump: skip
    f = briefs_frame(briefs)
    s = NewsMovers()
    now = pd.Timestamp(day) + pd.Timedelta(hours=9)
    w, at = s.live_snapshot(_cut(p, idx[304]), {"news_brief": f}, now)
    assert set(w.index) == {"S1", "S3", "SPY"} and w["S1"] == pytest.approx(0.05)
    assert at == pd.Timestamp(f"{day.date()} 06:05")
    later = pd.Timestamp(idx[311]) + pd.Timedelta(hours=9)             # 6 closes after the brief day
    f2 = briefs_frame(briefs + [_brief(str(idx[311].date()), "06:05", [])])   # today's brief: no new movers
    w2, _ = s.live_snapshot(_cut(p, idx[310]), {"news_brief": f2}, later)
    assert "S1" not in w2 and "S3" in w2                                # reversal expired, drift still held
    w3, _ = s.live_snapshot(_cut(p, idx[304]), {"news_brief": briefs_frame(
        [_brief(str(day.date()), "06:05", [("S1", -0.08, False, "reversal")], stand_down=True)])}, now)
    assert w3.sum() == 0                                                # stand-down: cash


def _cut(p, row):
    class C:
        pass
    c = C()
    c.close, c.membership = p.close.loc[:row], p.membership.loc[:row]
    return c
