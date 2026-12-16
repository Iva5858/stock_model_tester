"""Kalshi loader and odds providers (prediction-market experiments, PREREGISTRATION_pm1).

Offline: the JSON fixtures below are trimmed copies of real API responses
(recorded 2026-12-16); the network is never touched.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import data.kalshi as kalshi
from data.kalshi import (fee_per_contract, kalshi_fee, parse_candles, parse_markets, parse_series)
from experiments.provider_kalshi import (align_daily, fed_daily, isotonic_decreasing, ladder_stats,
                                         mid_probability, recession_daily, settled_rate)

# ── recorded fixtures ────────────────────────────────────────────────────────

LIVE_CANDLES = {"ticker": "KXFED-26DEC-T4.00", "candlesticks": [
    {"end_period_ts": 1793595600, "open_interest_fp": "57994.18",
     "price": {"close_dollars": "0.7300", "high_dollars": "0.7300", "low_dollars": "0.7100",
               "mean_dollars": "0.7298", "open_dollars": "0.7100", "previous_dollars": "0.7200"},
     "volume_fp": "163.53",
     "yes_ask": {"close_dollars": "0.7300", "high_dollars": "0.7400", "low_dollars": "0.7200",
                 "open_dollars": "0.7200"},
     "yes_bid": {"close_dollars": "0.7200", "high_dollars": "0.7200", "low_dollars": "0.7100",
                 "open_dollars": "0.7100"}}]}

HIST_CANDLES = {"ticker": "FED-22JULY-T2.25", "candlesticks": [
    {"end_period_ts": 1655006400, "open_interest": "10344.00",
     "price": {"close": "0.0700", "high": "0.0700", "low": "0.0700", "mean": "0.0700",
               "open": "0.0700", "previous": "0.0600"},
     "volume": "108.00",
     "yes_ask": {"close": "0.0700", "high": "0.0700", "low": "0.0700", "open": "0.0700"},
     "yes_bid": {"close": "0.0300", "high": "0.0300", "low": "0.0300", "open": "0.0300"}},
    {"end_period_ts": 1655092800, "open_interest": "0.00",
     "price": {"close": None, "high": None, "low": None, "mean": None, "open": None, "previous": "0.07"},
     "volume": "0.00",
     "yes_ask": {"close": "0.0700", "high": "0.0700", "low": "0.0600", "open": "0.0700"},
     "yes_bid": {"close": "0.0600", "high": "0.0600", "low": "0.0300", "open": "0.0300"}}]}

NEW_MARKET = {
    "ticker": "KXFED-26DEC-T5.25", "event_ticker": "KXFED-26DEC", "market_type": "binary",
    "strike_type": "greater", "floor_strike": 5.25, "open_time": "2025-08-06T14:30:00Z",
    "close_time": "2026-12-09T18:55:00Z", "expected_expiration_time": "2026-12-09T19:05:00Z",
    "settlement_ts": "2026-12-09T19:12:46.075551Z", "status": "finalized", "result": "no",
    "settlement_value_dollars": "0.0000", "expiration_value": "4.25", "volume_fp": "944.87",
    "open_interest_fp": "679.86", "last_price_dollars": "0.0100", "yes_sub_title": "Above 5.25%",
    "title": "Will the upper bound of the federal funds rate be above 5.25% following the Fed's Dec 9, 2026 meeting?"}

LEGACY_MARKET = {   # pre-2023 markets carry no strike_type / floor_strike
    "ticker": "FED-22MAY-T0.75", "event_ticker": "FED-22MAY", "open_time": "2021-12-27T15:00:00Z",
    "close_time": "2022-05-04T17:55:00Z", "settlement_ts": None, "status": "finalized",
    "result": "yes", "expiration_value": "1.00", "volume": 1200, "open_interest": 0,
    "title": "Will the federal funds rate be above 0.75% following the Fed's May meeting?"}

SERIES = [{"ticker": "KXFED", "title": "Fed funds rate", "category": "Economics", "frequency": "custom",
           "fee_type": "quadratic_with_maker_fees", "fee_multiplier": 1}]


# ── parsing ──────────────────────────────────────────────────────────────────

def test_parse_live_candles_dollar_fields_and_eastern_date():
    df = parse_candles(LIVE_CANDLES, "KXFED-26DEC-T4.00")
    r = df.iloc[0]
    assert (r.yes_bid_close, r.yes_ask_close, r.price_close) == (0.72, 0.73, 0.73)
    assert r.volume == pytest.approx(163.53) and r.open_interest == pytest.approx(57994.18)
    # ends 2026-11-02 05:00 UTC = midnight EST -> covers Sunday 2026-11-01
    assert r.end_ts == pd.Timestamp("2026-11-02 05:00", tz="UTC")
    assert r.date == pd.Timestamp("2026-11-01")


def test_parse_historical_candles_legacy_fields_and_missing_trades():
    df = parse_candles(HIST_CANDLES, "FED-22JULY-T2.25")
    assert list(df.date) == [pd.Timestamp("2022-06-11"), pd.Timestamp("2022-06-12")]   # 04:00 UTC = EDT midnight
    assert df.iloc[0].yes_bid_close == 0.03 and df.iloc[0].yes_ask_close == 0.07
    assert np.isnan(df.iloc[1].price_close)          # no trade that day
    assert df.iloc[1].yes_bid_close == 0.06          # quotes still there


def test_parse_candles_empty():
    df = parse_candles({"candlesticks": []}, "X")
    assert df.empty and list(df.columns) == kalshi.CANDLE_COLUMNS


def test_parse_markets_new_and_legacy():
    df = parse_markets([NEW_MARKET, LEGACY_MARKET], "KXFED", "historical")
    new, old = df.iloc[0], df.iloc[1]
    assert new.floor_strike == 5.25 and new.strike_type == "greater" and new.result == "no"
    assert new.close_time == pd.Timestamp("2026-12-09 18:55", tz="UTC")
    assert new.volume == pytest.approx(944.87) and new.last_price == 0.01
    assert np.isnan(old.floor_strike) and pd.isna(old.strike_type)
    assert pd.isna(old.settlement_ts) and old.volume == 1200
    assert set(df.series) == {"KXFED"} and set(df.source) == {"historical"}


def test_parse_series_fees():
    df = parse_series(SERIES)
    assert df.iloc[0].fee_type == "quadratic_with_maker_fees" and df.iloc[0].fee_multiplier == 1.0


# ── fees ─────────────────────────────────────────────────────────────────────

def test_kalshi_fee_formula_and_rounding():
    assert kalshi_fee(0.50, 100) == 1.75                          # 0.07 * 100 * 0.25
    assert kalshi_fee(0.10, 100) == 0.63                          # 0.07 * 100 * 0.09
    assert kalshi_fee(0.50, 1) == 0.02                            # 0.0175 rounds up to a cent
    assert kalshi_fee(0.50, 100, maker=True) == 0.0               # no maker fee on plain series
    assert kalshi_fee(0.50, 100, maker=True, fee_type="quadratic_with_maker_fees") == 0.44
    assert kalshi_fee(0.99, 100) == 0.07                          # 0.0693 -> 0.07


def test_fee_per_contract_is_never_below_alpaca():
    assert fee_per_contract(0.95) == 0.02                         # Kalshi 0.0034 < Alpaca 0.02
    assert fee_per_contract(0.50) == pytest.approx(0.02)          # Kalshi 1.75 / 100 = 0.0175 < 0.02
    assert fee_per_contract(0.50, multiplier=2.0) == pytest.approx(0.035)   # Kalshi 3.50 / 100


# ── HTTP: retry on 429, no network ───────────────────────────────────────────

def test_get_retries_on_429(monkeypatch):
    import requests

    calls = []

    def fake_get(url, params=None, timeout=None, headers=None):
        calls.append(headers["User-Agent"])
        if len(calls) < 3:
            return SimpleNamespace(status_code=429, headers={"Retry-After": "0"}, text="")
        return SimpleNamespace(status_code=200, headers={}, json=lambda: {"ok": 1})

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(kalshi.time, "sleep", lambda s: None)
    assert kalshi._get("/series") == {"ok": 1}
    assert len(calls) == 3
    assert calls[0] == "stock-research-script admin@example.org"


# ── implied-probability math ─────────────────────────────────────────────────

def test_mid_probability_spread_filter():
    p = mid_probability([0.72, 0.0, 0.30, 0.50, np.nan, 0.0], [0.73, 1.0, 0.45, 0.40, 0.5, 0.01])
    assert p[0] == pytest.approx(0.725)
    assert np.isnan(p[1])            # no quotes (0 / 1)
    assert np.isnan(p[2])            # 15c spread > 10c
    assert np.isnan(p[3])            # crossed
    assert np.isnan(p[4])            # missing bid
    assert p[5] == pytest.approx(0.005)


def test_isotonic_decreasing():
    np.testing.assert_allclose(isotonic_decreasing([0.9, 0.95, 0.5, 0.6, 0.1]),
                               [0.925, 0.925, 0.55, 0.55, 0.1])
    np.testing.assert_allclose(isotonic_decreasing([1.2, 0.5, -0.1]), [1.0, 0.5, 0.0])


def test_ladder_stats_known_distribution():
    # current 5.50; outcome: cut to 5.25 w.p. 0.6, hold 5.50 w.p. 0.3, hike 5.75 w.p. 0.1
    strikes = [5.00, 5.25, 5.50, 5.75]
    above = [1.0, 0.4, 0.1, 0.0]
    st = ladder_stats(strikes, above, current=5.50)
    assert st["exp_rate"] == pytest.approx(0.6 * 5.25 + 0.3 * 5.50 + 0.1 * 5.75)
    assert st["exp_change_bp"] == pytest.approx((st["exp_rate"] - 5.50) * 100)
    assert st["p_cut"] == pytest.approx(0.6)
    assert st["p_hike"] == pytest.approx(0.1)


def test_ladder_stats_tails_zero_bound_and_missing_strike():
    st = ladder_stats([0.25, 0.50, 0.75], [0.92, 0.3, 0.05], current=0.25)   # tails lumped at the ends
    assert st["exp_rate"] == pytest.approx(0.08 * 0.25 + 0.62 * 0.50 + 0.25 * 0.75 + 0.05 * 1.00)
    assert st["p_cut"] == 0.0 and st["p_hike"] == pytest.approx(0.92)
    st = ladder_stats([5.50, 5.75], [0.5, 0.1], current=5.50)    # no 5.25 strike: p_cut unknown
    assert np.isnan(st["p_cut"]) and st["p_hike"] == pytest.approx(0.5)


def test_ladder_stats_incomplete_ladder_gives_no_expected_rate():
    assert np.isnan(ladder_stats([4.00, 4.25], [0.05, 0.04], 4.0)["exp_rate"])        # mass below lowest
    assert np.isnan(ladder_stats([3.0, 3.25], [0.95, 0.6], 3.0)["exp_rate"])          # mass above highest
    assert np.isnan(ladder_stats([3.0, 3.75, 4.0], [0.95, 0.3, 0.02], 3.5)["exp_rate"])  # 0.65 hidden in a gap
    st = ladder_stats([3.0, 3.25, 3.75, 4.0], [0.95, 0.9, 0.85, 0.02], 3.5)            # gap holds only 0.05
    assert np.isfinite(st["exp_rate"]) and st["p_hike"] == pytest.approx(np.nan, nan_ok=True)


def test_settled_rate():
    assert settled_rate([0.25, 0.5, 0.75, 1.0], ["yes", "yes", "yes", "no"]) == 1.0
    assert settled_rate([0.25], ["no"]) == 0.25                      # zero lower bound
    assert np.isnan(settled_rate([0.5, 1.0], ["yes", "no"]))          # gap in the ladder
    assert np.isnan(settled_rate([0.5, 0.75], ["yes", "yes"]))        # above every strike


# ── point-in-time alignment ──────────────────────────────────────────────────

def test_align_daily_one_session_lag_and_weekends():
    sessions = pd.DatetimeIndex(["2026-11-05", "2026-11-06", "2026-11-09", "2026-11-10"])  # Thu Fri Mon Tue
    vals = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]},
                        index=pd.DatetimeIndex(["2026-11-05", "2026-11-06", "2026-11-07",
                                                "2026-11-08", "2026-11-09"]))
    out = align_daily(vals, sessions)["x"]
    assert np.isnan(out.loc["2026-11-05"])            # Thursday's candle closes after Thursday's session
    assert out.loc["2026-11-06"] == 1.0               # ... usable Friday
    assert out.loc["2026-11-09"] == 4.0               # Fri, Sat, Sun candles -> Monday, Sunday's wins
    assert out.loc["2026-11-10"] == 5.0


def _toy_fed():
    """Two meetings: M1 closes 2026-03-18 (hold at 4.00 -> settles 4.00), M2 on
    2026-04-29. M0 (settled 2026-01-28 at 4.00) sets the starting target."""
    rows = []

    def mk(ev, strike, close, settled, result):
        rows.append({"ticker": f"{ev}-T{strike:.2f}", "event_ticker": ev, "series": "KXFED",
                     "strike_type": "greater", "floor_strike": strike,
                     "open_time": pd.Timestamp("2025-12-01", tz="UTC"),
                     "close_time": pd.Timestamp(close, tz="UTC"),
                     "settlement_ts": pd.Timestamp(settled, tz="UTC") if settled else pd.NaT,
                     "result": result, "volume": 100.0, "status": "finalized" if result else "active"})

    for k, r in [(3.75, "yes"), (4.00, "no")]:
        mk("M0", k, "2026-01-28 18:55", "2026-01-28 19:10", r)
    for k, r in [(3.75, "yes"), (4.00, "no"), (4.25, "no")]:
        mk("M1", k, "2026-03-18 17:55", "2026-03-19 15:00", r)          # settles the next day
    for k in (3.75, 4.00, 4.25):
        mk("M2", k, "2026-04-29 17:55", None, None)
    markets = pd.DataFrame(rows)
    days = pd.date_range("2026-03-10", "2026-03-25", freq="D")
    cand = []
    for t, k, ev in zip(markets.ticker, markets.floor_strike, markets.event_ticker):
        if ev == "M0":
            continue
        for i, d in enumerate(days):
            p = {3.75: 0.95, 4.00: 0.3, 4.25: 0.05}[k] + (0.002 * i if ev == "M2" else 0.0)
            cand.append({"ticker": t, "date": d, "yes_bid_close": p - 0.01, "yes_ask_close": p + 0.01})
    return markets, pd.DataFrame(cand)


def test_fed_daily_next_meeting_and_settlement_gap():
    markets, candles = _toy_fed()
    d = fed_daily(markets, candles)
    assert d.loc["2026-03-12", "current_upper"] == 4.00
    assert d.loc["2026-03-12", "p_cut1"] == pytest.approx(1 - 0.95)    # 1 - P(> 3.75)
    assert d.loc["2026-03-12", "p_hike1"] == pytest.approx(0.3)
    assert np.isnan(d.loc["2026-03-18", "current_upper"])             # closed, not yet settled
    assert np.isnan(d.loc["2026-03-18", "p_cut1"])
    assert d.loc["2026-03-19", "current_upper"] == 4.00                # settled during 03-19
    assert d.loc["2026-03-19", "days_to_meeting1"] > 30                # next meeting is now M2


def test_rev3_is_a_fixed_meeting_revision():
    markets, candles = _toy_fed()
    # add a third and fourth meeting; M4's ladder sits higher (and is incomplete:
    # 0.30 of its mass is above 4.25), so mixing meetings would show a jump
    extra = []
    for ev, close in [("M3", "2026-06-17 17:55"), ("M4", "2026-07-29 17:55")]:
        for k in (3.75, 4.00, 4.25):
            extra.append({"ticker": f"{ev}-T{k:.2f}", "event_ticker": ev, "series": "KXFED",
                          "strike_type": "greater", "floor_strike": k,
                          "open_time": pd.Timestamp("2025-12-01", tz="UTC"),
                          "close_time": pd.Timestamp(close, tz="UTC"), "settlement_ts": pd.NaT,
                          "result": None, "volume": 100.0, "status": "active"})
    markets = pd.concat([markets, pd.DataFrame(extra)], ignore_index=True)
    days = pd.date_range("2026-03-10", "2026-03-25", freq="D")
    rows = []
    for i, d in enumerate(days):
        for k, m3, m4 in [(3.75, 0.95, 0.99), (4.00, 0.30, 0.70), (4.25, 0.02, 0.30)]:
            for ev, p in (("M3", m3 + (0.004 * i if k == 4.00 else 0.0)), ("M4", m4)):
                rows.append({"ticker": f"{ev}-T{k:.2f}", "date": d,
                             "yes_bid_close": p - 0.01, "yes_ask_close": p + 0.01})
    d = fed_daily(markets, pd.concat([candles, pd.DataFrame(rows)], ignore_index=True))
    # before M1 closes, the third upcoming meeting is M3: P(> 4.00) rises 0.004 a day,
    # moving that much mass from 4.00 to 4.25
    assert d.loc["2026-03-17", "rev3_bp"] == pytest.approx(0.004 * 7 * 0.25 * 100)
    # after M1 closes, the third meeting is M4: its ladder is incomplete, so no
    # expected rate and no revision (never a jump from M3's level)
    assert np.isnan(d.loc["2026-03-19", "exp_rate3"]) and np.isnan(d.loc["2026-03-19", "rev3_bp"])


def test_fed_signal_has_no_lookahead():
    """A session s uses only candle days before s, so every session up to
    calendar day D + 1 is the same whether or not anything after day D
    (later candles, later settlements and results) exists."""
    markets, candles = _toy_fed()
    sessions = pd.bdate_range("2026-03-10", "2026-03-26")
    full = align_daily(fed_daily(markets, candles), sessions)
    for cut in pd.date_range("2026-03-12", "2026-03-22", freq="D"):
        end = (cut + pd.Timedelta(days=1)).tz_localize("America/New_York").tz_convert("UTC")
        m = markets.copy()
        late = m["settlement_ts"].isna() | (m["settlement_ts"] >= end)
        m.loc[late, ["result", "settlement_ts"]] = [None, pd.NaT]
        part = align_daily(fed_daily(m, candles[candles.date <= cut]), sessions)
        upto = sessions[sessions <= cut + pd.Timedelta(days=1)]
        pd.testing.assert_frame_equal(full.loc[upto], part.loc[upto])


def test_recession_daily_uses_current_year_market():
    # the 2025 market closes in January 2026, so its year comes from the ticker
    markets = pd.DataFrame({"ticker": ["RECSSNBER-25", "KXRECSSNBER-26"], "close_time": pd.to_datetime(
        ["2026-01-31 13:25", "2027-01-31 13:25"], utc=True), "volume": [1.0, 1.0]})
    candles = pd.DataFrame({"ticker": ["RECSSNBER-25", "KXRECSSNBER-26", "RECSSNBER-25", "KXRECSSNBER-26"],
                            "date": pd.to_datetime(["2025-12-30", "2025-12-30", "2026-01-02", "2026-01-02"]),
                            "yes_bid_close": [0.10, 0.30, 0.05, 0.40], "yes_ask_close": [0.12, 0.32, 0.07, 0.42]})
    s = recession_daily(markets, candles)
    assert s.loc["2025-12-30"] == pytest.approx(0.11)
    assert s.loc["2026-01-02"] == pytest.approx(0.41)


def test_providers_registered():
    from experiments.providers import list_signal_providers
    assert {"kalshi_fed", "kalshi_recession"} <= set(list_signal_providers())


def test_kalshi_fed_provider_offline(monkeypatch):
    import experiments.provider_kalshi as pk
    markets, candles = _toy_fed()
    monkeypatch.setattr(pk, "load_markets", lambda s, refresh=False: markets)
    monkeypatch.setattr(pk, "load_candles", lambda s, refresh=False, markets=None: candles)
    panel = SimpleNamespace(close=pd.DataFrame(index=pd.bdate_range("2026-03-09", "2026-03-27")))
    out, diag = pk.kalshi_fed(panel)
    assert list(out.index) == list(panel.close.index)
    assert np.isnan(out.loc["2026-03-10", "p_cut1"])                   # first candle day 03-10 -> 03-11
    assert out.loc["2026-03-11", "p_cut1"] == pytest.approx(0.05)
    assert diag["kalshi_fed_first_usable_year"] == 2026.0


def test_load_candles_resumes_from_checkpoint(tmp_path, monkeypatch):
    markets = parse_markets([NEW_MARKET, dict(NEW_MARKET, ticker="KXFED-26DEC-T5.00"),
                             dict(NEW_MARKET, ticker="KXFED-26DEC-T4.75")], "KXFED", "live")
    fetched = []

    def fake_fetch(m, now):
        fetched.append(m["ticker"])
        if len(fetched) == 3:
            raise KeyboardInterrupt                  # interrupted after two markets
        return parse_candles(LIVE_CANDLES, m["ticker"])

    monkeypatch.setattr(kalshi, "_fetch_candles", fake_fetch)
    with pytest.raises(KeyboardInterrupt):
        kalshi.load_candles("KXFED", cache_dir=tmp_path, markets=markets, checkpoint_every=1)
    assert (tmp_path / "candles_KXFED.partial.parquet").exists()
    fetched.clear()
    monkeypatch.setattr(kalshi, "_fetch_candles", lambda m, now: (fetched.append(m["ticker"]),
                                                                  parse_candles(LIVE_CANDLES, m["ticker"]))[1])
    df = kalshi.load_candles("KXFED", cache_dir=tmp_path, markets=markets)
    assert fetched == ["KXFED-26DEC-T4.75"]          # only the market not yet saved
    assert df.ticker.nunique() == 3
    assert not (tmp_path / "candles_KXFED.partial.parquet").exists()
    assert kalshi.load_candles("KXFED", cache_dir=tmp_path).equals(df)   # cached, no fetch


def test_loader_registered():
    from data import get_loader_class
    assert get_loader_class("kalshi") is kalshi.KalshiLoader
