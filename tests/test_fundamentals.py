"""Offline tests for the SEC fundamentals pipeline (no network)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.sec_fundamentals import (extract_annual_records, point_in_time_records,  # noqa: E402
                                   split_factor_after)
from experiments.provider_fundamentals import (FEATURES, build_fundamental_frames,  # noqa: E402
                                               daily_features, filing_features)
from strategy.library.fundamentals import quality_value_score  # noqa: E402


def _f(end, val, accn, filed, form="10-K", fp="FY", start=None, frame=None):
    d = {"end": end, "val": val, "accn": accn, "fy": int(filed[:4]), "fp": fp, "form": form,
         "filed": filed}
    if start:
        d["start"] = start
    if frame:
        d["frame"] = frame
    return d


def _cf(gaap: dict, dei: dict | None = None) -> dict:
    facts = {"us-gaap": {k: {"units": {"USD": v}} for k, v in gaap.items()}}
    if dei:
        facts["dei"] = {k: {"units": {"shares": v}} for k, v in dei.items()}
    return {"cik": 1, "entityName": "TEST", "facts": facts}


A1, A2, AA, Q = "0001-10-000001", "0001-11-000002", "0001-11-000003", "0001-10-000009"


@pytest.fixture
def company():
    gaap = {
        "Revenues": [
            _f("2010-12-31", 50.0, A1, "2010-02-20", start="2010-01-01"),
            _f("2009-12-31", 40.0, A1, "2010-02-20", start="2009-01-01"),
            # quarterly sub-period tagged FY inside the 10-K: must be ignored
            _f("2010-12-31", 14.0, A1, "2010-02-20", start="2010-10-01"),
            # 10-Q value: ignored
            _f("2010-06-30", 25.0, Q, "2010-08-01", form="10-Q", fp="Q2", start="2010-01-01"),
            # next year's 10-K repeats 2010 as a comparative (duplicate frame)
            _f("2010-12-31", 50.0, A2, "2011-02-25", start="2010-01-01", frame="CY2010"),
            _f("2011-12-31", 60.0, A2, "2011-02-25", start="2011-01-01"),
        ],
        "NetIncomeLoss": [
            _f("2010-12-31", 5.0, A1, "2010-02-20", start="2010-01-01"),
            _f("2011-12-31", 6.0, A2, "2011-02-25", start="2011-01-01"),
            # amendment restates 2011 net income
            _f("2011-12-31", 4.0, AA, "2011-06-01", form="10-K/A", start="2011-01-01"),
        ],
        "GrossProfit": [_f("2010-12-31", 20.0, A1, "2010-02-20", start="2010-01-01"),
                        _f("2011-12-31", 24.0, A2, "2011-02-25", start="2011-01-01")],
        "NetCashProvidedByUsedInOperatingActivities": [
            _f("2010-12-31", 7.0, A1, "2010-02-20", start="2010-01-01"),
            _f("2011-12-31", 9.0, A2, "2011-02-25", start="2011-01-01")],
        "StockholdersEquity": [_f("2010-12-31", 40.0, A1, "2010-02-20"),
                               _f("2011-12-31", 45.0, A2, "2011-02-25")],
    }
    gaap["Assets"] = [_f("2009-12-31", 90.0, A1, "2010-02-20"), _f("2010-12-31", 100.0, A1, "2010-02-20"),
                      _f("2010-12-31", 100.0, A2, "2011-02-25"), _f("2011-12-31", 120.0, A2, "2011-02-25")]
    dei = {"EntityCommonStockSharesOutstanding": [
        _f("2010-02-10", 10e6, A1, "2010-02-20"),  # two share classes on the cover
        _f("2010-02-10", 2e6, A1, "2010-02-20"),
        _f("2011-02-10", 24e6, A2, "2011-02-25"),
    ]}
    return _cf(gaap, dei)


def test_fact_selection_fy_10k_and_duplicates(company):
    r = extract_annual_records(company).set_index("accn")
    assert set(r.index) == {A1, A2, AA}          # the 10-Q accession is not a record
    a1 = r.loc[A1]
    assert a1["period_end"] == pd.Timestamp("2010-12-31")
    assert a1["revenue"] == 50.0 and a1["revenue_prior"] == 40.0   # quarterly 14 ignored
    assert a1["assets"] == 100.0 and a1["assets_prior"] == 90.0
    assert a1["gross_profit"] == 20.0 and a1["net_income"] == 5.0 and a1["cfo"] == 7.0
    assert a1["shares"] == 12e6                   # classes summed
    a2 = r.loc[A2]
    assert a2["revenue"] == 60.0 and a2["revenue_prior"] == 50.0   # comparative never "current"
    assert r.loc[AA, "form"] == "10-K/A" and r.loc[AA, "net_income"] == 4.0


def test_gross_profit_from_cost_when_not_reported():
    gaap = {"Assets": [_f("2010-12-31", 100.0, A1, "2011-02-01")],
            "SalesRevenueNet": [_f("2010-12-31", 80.0, A1, "2011-02-01", start="2010-01-01")],
            "CostOfGoodsSold": [_f("2010-12-31", 50.0, A1, "2011-02-01", start="2010-01-01")]}
    r = extract_annual_records(_cf(gaap))
    assert r["gross_profit"].iloc[0] == 30.0


def test_placeholder_share_count_is_missing():
    gaap = {"Assets": [_f("2010-12-31", 100.0, A1, "2011-02-01")]}
    dei = {"EntityCommonStockSharesOutstanding": [_f("2011-01-20", 12345.0, A1, "2011-02-01")]}
    r = extract_annual_records(_cf(gaap, dei))
    assert np.isnan(r["shares"].iloc[0]) and pd.isna(r["shares_date"].iloc[0])


def test_amendment_overrides_same_period_and_inherits_rest(company):
    pit = point_in_time_records(extract_annual_records(company))
    assert list(pit["filed"]) == [pd.Timestamp(d) for d in ("2010-02-20", "2011-02-25", "2011-06-01")]
    amended = pit.iloc[2]
    assert amended["net_income"] == 4.0           # restated value
    assert amended["assets"] == 120.0             # inherited from the original 10-K
    assert pit.iloc[1]["prev_assets"] == 100.0 and pit.iloc[1]["prev_shares"] == 12e6


def test_late_amendment_for_older_year_does_not_replace_current():
    gaap = {"Assets": [_f("2010-12-31", 100.0, A1, "2011-02-01"), _f("2011-12-31", 130.0, A2, "2012-02-01"),
                       _f("2010-12-31", 999.0, AA, "2012-05-01", form="10-K/A")]}
    pit = point_in_time_records(extract_annual_records(_cf(gaap)))
    assert pit["assets"].iloc[-1] == 130.0
    assert len(pit) == 2


def _dates():
    return pd.bdate_range("2010-01-04", "2013-12-31")


def test_point_in_time_availability_and_staleness(company):
    dates = _dates()
    pit = point_in_time_records(extract_annual_records(company))
    feats = filing_features(pit)
    px = pd.Series(10.0, index=dates)
    d = daily_features(dates, feats, px, px)
    gpa = d["gross_profitability"]
    # Filed Saturday 2010-02-20 -> usable from Monday 2010-02-22, not before.
    assert np.isnan(gpa.loc["2010-02-19"])
    assert gpa.loc["2010-02-22"] == pytest.approx(0.2)
    # Filed Friday 2011-02-25 -> old value on the filing day itself, new one after.
    assert gpa.loc["2011-02-25"] == pytest.approx(0.2)
    assert gpa.loc["2011-02-28"] == pytest.approx(24 / 120)
    # Amendment filed 2011-06-01 changes ROA from the next session.
    assert d["roa"].loc["2011-06-01"] == pytest.approx(6 / 120)
    assert d["roa"].loc["2011-06-02"] == pytest.approx(4 / 120)
    # Last filing 2011-06-01: stale after 18 months (2012-12-01).
    assert np.isfinite(gpa.loc["2012-11-30"])
    assert gpa.loc["2012-12-03":].isna().all()


def test_yoy_growth(company):
    pit = point_in_time_records(extract_annual_records(company))
    f = filing_features(pit).set_index("filed")
    assert f.loc["2010-02-20", "asset_growth"] == pytest.approx(100 / 90 - 1)
    assert f.loc["2010-02-20", "sales_growth"] == pytest.approx(50 / 40 - 1)
    assert f.loc["2011-02-25", "sales_growth"] == pytest.approx(60 / 50 - 1)
    assert f.loc["2011-02-25", "share_issuance"] == pytest.approx(24 / 12 - 1)  # no split
    # A 2-for-1 split between the two cover dates is not issuance.
    splits = pd.Series([2.0], index=[pd.Timestamp("2011-08-01")])
    f2 = filing_features(pit, splits).set_index("filed")
    assert f2.loc["2011-02-25", "share_issuance"] == pytest.approx(24 / 12 - 1)  # split after both
    splits = pd.Series([2.0], index=[pd.Timestamp("2010-06-01")])  # between cover dates
    f3 = filing_features(pit, splits).set_index("filed")
    assert f3.loc["2011-02-25", "share_issuance"] == pytest.approx(24 / (12 * 2) - 1)


def test_split_factor_after():
    s = pd.Series([2.0, 3.0], index=pd.to_datetime(["2011-01-10", "2012-01-10"]))
    out = split_factor_after(s, pd.to_datetime(["2010-01-01", "2011-01-10", "2011-06-01", "2013-01-01"]))
    assert np.allclose(out.to_numpy(), [6.0, 3.0, 3.0, 1.0])


def test_market_cap_split_invariant(company):
    """Book-to-market must not jump on a split day, and must equal
    equity / (shares x raw price) right after the filing."""
    dates = _dates()
    pit = point_in_time_records(extract_annual_records(company))
    split_day = pd.Timestamp("2011-09-01")
    splits = pd.Series([4.0], index=[split_day])
    raw = pd.Series(100.0, index=dates)
    raw[dates >= split_day] = 25.0                       # traded price after a 4:1 split
    yahoo_close = raw / split_factor_after(splits, dates)  # Yahoo Close: split-adjusted to today
    divf = pd.Series(np.linspace(0.95, 1.0, len(dates)), index=dates)  # dividend adjustment drift
    adj = yahoo_close * divf
    d = daily_features(dates, filing_features(pit, splits), adj, yahoo_close)
    bm = d["book_to_market"]
    # Right after the 2011-02-25 10-K: equity 45 / (24 shares x $100)
    assert bm.loc["2011-02-28"] == pytest.approx(45 / (24e6 * 100), rel=1e-9)
    before = bm.loc[: split_day - pd.Timedelta(days=1)].iloc[-1]
    after = bm.loc[split_day]
    assert after == pytest.approx(before, rel=1e-3)
    # Same result whether or not a *later* split exists in the downloaded history.
    later = pd.Series([4.0, 2.0], index=[split_day, pd.Timestamp("2013-06-03")])
    yc2 = raw.copy()
    yc2[dates >= pd.Timestamp("2013-06-03")] = 12.5
    yc2 = yc2 / split_factor_after(later, dates)
    d2 = daily_features(dates, filing_features(pit, later), yc2 * divf, yc2)
    pd.testing.assert_series_equal(d2["book_to_market"].loc[:"2012-12-31"], bm.loc[:"2012-12-31"],
                                   check_names=False)


def test_build_frames_and_quality_value_score(company):
    dates = _dates()
    recs = extract_annual_records(company)
    records = pd.concat([recs.assign(ticker="AAA"), recs.assign(ticker="BBB", assets=recs["assets"] * 2)])
    px = pd.DataFrame(10.0, index=dates, columns=["AAA", "BBB", "SPY"])
    frames = build_fundamental_frames(dates, px.columns, records, px, px, pd.DataFrame())
    assert set(frames) == set(FEATURES)
    assert frames["roa"]["SPY"].isna().all()
    assert frames["gross_profitability"].loc["2011-03-01", "BBB"] == pytest.approx(24 / 240)
    valid = pd.DataFrame(True, index=dates, columns=px.columns)
    score = quality_value_score(frames, valid)
    assert score["SPY"].isna().all()
    row = score.loc["2011-03-01"]
    assert np.isfinite(row["AAA"]) and np.isfinite(row["BBB"])
