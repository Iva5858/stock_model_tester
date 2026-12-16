"""Offline rule-level tests for pre-registration v6 rows 3-4 (SUE and net
payout from SEC XBRL), on tiny synthetic company-facts dicts."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.sec_quarterly import (eps_split_adjusted, extract_annual_payout,  # noqa: E402
                                extract_quarterly_eps, point_in_time_payout)
from experiments.provider_earnings_surprise import _place_events, sue_events  # noqa: E402


def _fact(start, end, val, filed, form="10-Q", fp="Q1", accn=None):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form, "fp": fp,
            "accn": accn or f"acc-{filed}-{form}"}


def _cf(eps_rows=None, basic_rows=None, usd=None):
    g = {}
    if eps_rows:
        g["EarningsPerShareDiluted"] = {"units": {"USD/shares": eps_rows}}
    if basic_rows:
        g["EarningsPerShareBasic"] = {"units": {"USD/shares": basic_rows}}
    for tag, rows in (usd or {}).items():
        g[tag] = {"units": {"USD": rows}}
    return {"facts": {"us-gaap": g}}


# ── Quarterly EPS ────────────────────────────────────────────────────────────

def test_q4_derived_from_annual_when_not_reported():
    rows = [_fact("2014-01-01", "2014-03-31", 1.0, "2014-05-01"),
            _fact("2014-04-01", "2014-06-30", 2.0, "2014-08-01", fp="Q2"),
            _fact("2014-07-01", "2014-09-30", 3.0, "2014-11-01", fp="Q3"),
            _fact("2014-01-01", "2014-12-31", 10.0, "2015-02-20", form="10-K", fp="FY")]
    out = extract_quarterly_eps(_cf(rows))
    q4 = out[out["period_end"] == "2014-12-31"].iloc[0]
    assert q4["derived"] and q4["eps"] == pytest.approx(4.0)
    assert q4["filed"] == pd.Timestamp("2015-02-20")
    assert len(out) == 4


def test_q4_direct_value_wins_and_no_derivation_without_three_quarters():
    rows = [_fact("2014-04-01", "2014-06-30", 2.0, "2014-08-01", fp="Q2"),
            _fact("2014-07-01", "2014-09-30", 3.0, "2014-11-01", fp="Q3"),
            _fact("2014-01-01", "2014-12-31", 10.0, "2015-02-20", form="10-K", fp="FY")]
    out = extract_quarterly_eps(_cf(rows))
    assert not (out["period_end"] == "2014-12-31").any()  # Q1 missing -> no Q4
    rows2 = rows + [_fact("2014-01-01", "2014-03-31", 1.0, "2014-05-01"),
                    _fact("2014-10-01", "2014-12-31", 3.5, "2015-02-20", form="10-K", fp="FY")]
    out2 = extract_quarterly_eps(_cf(rows2))
    q4 = out2[out2["period_end"] == "2014-12-31"].iloc[0]
    assert not q4["derived"] and q4["eps"] == pytest.approx(3.5)


def test_first_reported_value_and_basic_fallback():
    rows = [_fact("2014-01-01", "2014-03-31", 1.0, "2014-05-01"),
            # restated in a later filing: ignored (as first reported)
            _fact("2014-01-01", "2014-03-31", 9.0, "2015-05-01", accn="later")]
    basic = [_fact("2014-04-01", "2014-06-30", 2.0, "2014-08-01", fp="Q2"),
             _fact("2014-01-01", "2014-03-31", 1.1, "2014-05-01")]
    out = extract_quarterly_eps(_cf(rows, basic))
    assert out.set_index("period_end").loc["2014-03-31", "eps"] == pytest.approx(1.0)
    assert out.set_index("period_end").loc["2014-06-30", "tag"] == "EarningsPerShareBasic"


def test_split_adjustment_uses_filing_date_basis():
    ev = pd.DataFrame({"period_end": pd.to_datetime(["2013-03-31", "2014-03-31"]),
                       "filed": pd.to_datetime(["2013-05-01", "2014-08-01"]), "eps": [7.0, 1.5]})
    splits = pd.Series([7.0], index=pd.to_datetime(["2014-06-09"]))
    adj = eps_split_adjusted(ev, splits)
    # both on the post-split basis: 7.0 / 7 = 1.0 ; 1.5 / 1 = 1.5
    assert adj["eps_adj"].tolist() == pytest.approx([1.0, 1.5])


# ── SUE formula ──────────────────────────────────────────────────────────────

def _quarters(n, eps, filed_lag_days=30, start="2010-03-31"):
    ends = pd.date_range(start, periods=n, freq="QE")
    return pd.DataFrame({"period_end": ends, "filed": ends + pd.Timedelta(days=filed_lag_days),
                         "eps_adj": eps})


def test_sue_formula_and_min_four_differences():
    eps = np.array([1, 1, 1, 1, 1.1, 1.2, 1.0, 1.3, 1.4, 1.1, 1.5, 1.2, 2.0], dtype=float)
    ev = sue_events(_quarters(len(eps), eps))
    sd = np.array(eps[4:] - eps[:-4])
    # last quarter (i=12): d = eps12 - eps8, std over diffs of i=4..11
    expected = (eps[12] - eps[8]) / np.std(sd[0:8], ddof=1)
    assert ev["sue"].iloc[12] == pytest.approx(expected)
    # i=8 has prior diffs only for i=4..7 (4) -> defined; i=7 has 3 -> NaN
    assert np.isfinite(ev["sue"].iloc[8])
    assert np.isnan(ev["sue"].iloc[7])
    assert ev["sue"].iloc[:8].isna().all()


def test_sue_ignores_values_filed_later():
    eps = np.array([1, 1, 1, 1, 1.1, 1.2, 1.0, 1.3, 1.4, 1.1, 1.5, 1.2, 2.0], dtype=float)
    q = _quarters(len(eps), eps)
    q.loc[4, "filed"] = pd.Timestamp("2030-01-01")  # a history value made public only later
    ev = sue_events(q)
    sd = eps[4:] - eps[:-4]
    expected = (eps[12] - eps[8]) / np.std(sd[[1, 2, 3, 5, 6, 7]], ddof=1)  # slots 4, 8 need eps4
    assert ev["sue"].iloc[12] == pytest.approx(expected)


# ── Availability and staleness ───────────────────────────────────────────────

def test_available_after_filing_and_stale_after_120_days():
    dates = pd.bdate_range("2015-01-01", "2015-12-31")
    ev = pd.DataFrame({"period_end": pd.to_datetime(["2014-12-31"]),
                       "filed": pd.to_datetime(["2015-02-10"]), "sue": [2.5]})
    s = _place_events(dates, ev, "sue", pd.Timedelta(days=120))
    assert np.isnan(s.loc["2015-02-10"])           # not on the filing date itself
    assert s.loc["2015-02-11"] == 2.5              # first session after
    assert s.loc["2015-06-10"] == 2.5              # filed + 120 days
    assert np.isnan(s.loc["2015-06-11"])           # stale


def test_newer_quarter_with_nan_replaces_and_older_period_ignored():
    dates = pd.bdate_range("2015-01-01", "2015-12-31")
    ev = pd.DataFrame({"period_end": pd.to_datetime(["2014-12-31", "2015-03-31", "2014-09-30"]),
                       "filed": pd.to_datetime(["2015-02-10", "2015-05-01", "2015-05-15"]),
                       "sue": [2.5, np.nan, 9.0]})
    s = _place_events(dates, ev, "sue", pd.Timedelta(days=120))
    assert s.loc["2015-04-30"] == 2.5
    assert s.loc["2015-05-04":"2015-08-01"].isna().all()


# ── Net payout ───────────────────────────────────────────────────────────────

def _cash(start, end, val, filed, form="10-K", accn=None):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form, "fp": "FY",
            "accn": accn or f"k-{filed}"}


def test_net_payout_missing_items_and_amendment():
    usd = {"PaymentsOfDividendsCommonStock": [_cash("2014-01-01", "2014-12-31", 100.0, "2015-02-20")],
           "PaymentsForRepurchaseOfCommonStock": [_cash("2014-01-01", "2014-12-31", 50.0, "2015-02-20"),
                                                  _cash("2014-01-01", "2014-12-31", 70.0, "2015-04-01",
                                                        form="10-K/A", accn="amend")],
           # 2015 10-K reports only issuance -> others count as 0
           "ProceedsFromIssuanceOfCommonStock": [_cash("2015-01-01", "2015-12-31", 30.0, "2016-02-20")]}
    rec = extract_annual_payout(_cf(usd=usd))
    pit = point_in_time_payout(rec).set_index("filed")
    assert pit.loc["2015-02-20", "net_payout"] == pytest.approx(150.0)
    assert pit.loc["2015-04-01", "net_payout"] == pytest.approx(170.0)  # amendment overrides buybacks
    assert pit.loc["2016-02-20", "net_payout"] == pytest.approx(-30.0)


def test_net_payout_nan_when_no_item_reported_and_not_before_filing():
    rec = pd.DataFrame({"accn": ["a"], "form": ["10-K"], "filed": pd.to_datetime(["2015-02-20"]),
                        "period_end": pd.to_datetime(["2014-12-31"]), "dividends": [np.nan],
                        "repurchases": [np.nan], "issuance": [np.nan]})
    assert np.isnan(point_in_time_payout(rec)["net_payout"].iloc[0])
    usd = {"PaymentsOfDividends": [_cash("2014-01-01", "2014-12-31", 100.0, "2015-02-20")]}
    pit = point_in_time_payout(extract_annual_payout(_cf(usd=usd)))
    dates = pd.bdate_range("2015-01-01", "2016-12-31")
    s = _place_events(dates, pit, "net_payout", pd.DateOffset(months=18))
    assert s.loc[:"2015-02-20"].isna().all()
    assert s.loc["2015-02-23"] == 100.0
    assert s.loc["2016-08-19"] == 100.0 and np.isnan(s.loc["2016-08-22"])
