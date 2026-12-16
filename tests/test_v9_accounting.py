"""Offline tests for the v9 section C accounting signals (trials 197–199):
cash-based operating profitability, the Piotroski F-score and R&D / market cap."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.sec_fundamentals import (ACCOUNTING_COLUMNS, extract_accounting_records,  # noqa: E402
                                   extract_annual_records)
from experiments.provider_fundamentals import (FSCORE_FILING_POINTS, accounting_features,  # noqa: E402
                                               accounting_pit, build_accounting_frames)
from strategy.library.archive.accounting import piotroski_weights  # noqa: E402

A1, A2 = "0001-10-000001", "0001-11-000002"


def _f(end, val, accn, filed, start=None, form="10-K"):
    d = {"end": end, "val": val, "accn": accn, "fy": int(filed[:4]), "fp": "FY", "form": form,
         "filed": filed}
    if start:
        d["start"] = start
    return d


def _cf(gaap: dict) -> dict:
    return {"cik": 1, "entityName": "TEST", "facts": {"us-gaap": {k: {"units": {"USD": v}}
                                                                  for k, v in gaap.items()}}}


# ── extraction ───────────────────────────────────────────────────────────────

@pytest.fixture
def company():
    y10, y11 = ("2010-01-01", "2010-12-31"), ("2011-01-01", "2011-12-31")
    flow = lambda v, per, a, filed: _f(per[1], v, a, filed, start=per[0])  # noqa: E731
    return _cf({
        "Revenues": [flow(100.0, y10, A1, "2011-02-20"), flow(120.0, y11, A2, "2012-02-20")],
        # no GrossProfit tag: gross profit falls back to revenue − cost
        "CostOfRevenue": [flow(60.0, y10, A1, "2011-02-20"), flow(66.0, y11, A2, "2012-02-20")],
        "OperatingIncomeLoss": [flow(15.0, y10, A1, "2011-02-20"), flow(20.0, y11, A2, "2012-02-20"),
                                # prior-year comparative inside the 2011 10-K: never "current"
                                flow(99.0, y10, A2, "2012-02-20")],
        # A2 reports acquired in-process R&D only under the plain tag: the larger wins
        "ResearchAndDevelopmentExpense": [flow(5.0, y10, A1, "2011-02-20"), flow(1.0, y11, A2, "2012-02-20")],
        "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost": [flow(7.0, y11, A2, "2012-02-20")],
        "Assets": [_f("2010-12-31", 200.0, A1, "2011-02-20"), _f("2011-12-31", 220.0, A2, "2012-02-20"),
                   _f("2010-12-31", 200.0, A2, "2012-02-20")],
        "AccountsReceivableNetCurrent": [_f("2010-12-31", 10.0, A1, "2011-02-20"),
                                         _f("2011-12-31", 13.0, A2, "2012-02-20"),
                                         _f("2010-12-31", 11.0, A2, "2012-02-20")],
        "InventoryNet": [_f("2011-12-31", 8.0, A2, "2012-02-20")],
        "AccountsPayableCurrent": [_f("2010-12-31", 4.0, A1, "2011-02-20"),
                                   _f("2011-12-31", 6.0, A2, "2012-02-20")],
        "AssetsCurrent": [_f("2010-12-31", 50.0, A1, "2011-02-20"), _f("2011-12-31", 60.0, A2, "2012-02-20")],
        "LiabilitiesCurrent": [_f("2010-12-31", 25.0, A1, "2011-02-20"),
                               _f("2011-12-31", 25.0, A2, "2012-02-20")],
        "LongTermDebtNoncurrent": [_f("2010-12-31", 40.0, A1, "2011-02-20")],
    })


def test_extraction_adds_columns_and_keeps_base(company):
    acc = extract_accounting_records(company)
    base = extract_annual_records(company)
    assert list(acc.columns) == ACCOUNTING_COLUMNS
    pd.testing.assert_frame_equal(acc[base.columns], base)
    r = acc.set_index("accn")
    assert r.loc[A1, "operating_income"] == 15.0 and r.loc[A2, "operating_income"] == 20.0
    assert r.loc[A1, "rd"] == 5.0 and r.loc[A2, "rd"] == 7.0
    assert r.loc[A2, "receivables"] == 13.0 and r.loc[A2, "inventory"] == 8.0
    assert np.isnan(r.loc[A1, "inventory"]) and np.isnan(r.loc[A2, "lt_debt"])
    # gross-margin fallback: GrossProfit missing -> revenue − cost of revenue
    assert r.loc[A1, "gross_profit"] == 40.0 and r.loc[A2, "gross_profit"] == 54.0


def test_cbop_from_extracted_filings(company):
    rec = extract_accounting_records(company).assign(ticker="X")
    feats = accounting_features(accounting_pit(rec)).set_index("filed")
    # first 10-K: no previous year, so every Δ counts as 0
    assert feats.loc["2011-02-20", "cbop"] == pytest.approx((15 + 5) / 200)
    # second: ΔAR = 13 − 10 (previous 10-K, not the comparative 11), Δinventory missing -> 0, ΔAP = 2
    assert feats.loc["2012-02-20", "cbop"] == pytest.approx((20 + 7 - 3 - 0 + 2) / 220)


# ── CbOP and F-score on hand-built point-in-time rows ────────────────────────

FULL = dict(operating_income=20.0, rd=5.0, assets=100.0, receivables=12.0, inventory=9.0, payables=7.0,
            net_income=8.0, cfo=10.0, lt_debt=20.0, assets_current=60.0, liabilities_current=30.0,
            revenue=80.0, gross_profit=40.0, shares=1e7,
            prev_assets=100.0, prev_receivables=10.0, prev_inventory=10.0, prev_payables=5.0,
            prev_net_income=5.0, prev_lt_debt=30.0, prev_assets_current=50.0,
            prev_liabilities_current=30.0, prev_revenue=70.0, prev_gross_profit=30.0)


def _pit(**over) -> pd.DataFrame:
    row = {**FULL, **over}
    return pd.DataFrame([{"filed": pd.Timestamp("2015-02-20"), **row}])


def _feat(**over) -> pd.Series:
    return accounting_features(_pit(**over)).iloc[0]


def test_cbop_formula():
    assert _feat()["cbop"] == pytest.approx((20 + 5 - 2 - (-1) + 2) / 100)


def test_cbop_missing_rd_and_deltas_count_as_zero():
    f = _feat(rd=np.nan, prev_receivables=np.nan, inventory=np.nan, prev_payables=np.nan)
    assert f["cbop"] == pytest.approx(20 / 100)


@pytest.mark.parametrize("missing", ["operating_income", "assets"])
def test_cbop_requires_operating_income_and_assets(missing):
    assert np.isnan(_feat(**{missing: np.nan})["cbop"])


def test_all_eight_filing_points_scored():
    f = _feat()
    assert all(f[p] == 1.0 for p in FSCORE_FILING_POINTS)
    assert f["fscore_filing"] == 8.0


@pytest.mark.parametrize("point,over,total", [
    ("f_roa", {"net_income": -1.0, "prev_net_income": -5.0}, 7.0),   # loss, but smaller than last year
    ("f_cfo", {"cfo": -1.0}, 6.0),                     # CFO < 0 also puts it below net income
    ("f_droa", {"prev_net_income": 9.0}, 7.0),
    ("f_accrual", {"cfo": 7.0}, 7.0),                  # CFO below net income (still > 0)
    ("f_dlever", {"lt_debt": 30.0}, 7.0),              # leverage unchanged: not < 0
    ("f_dliquid", {"prev_assets_current": 60.0}, 7.0),  # current ratio unchanged
    ("f_dmargin", {"prev_gross_profit": 40.0 * 70 / 80}, 7.0),
    ("f_dturn", {"prev_revenue": 80.0}, 7.0),
])
def test_each_point_can_fail(point, over, total):
    f = _feat(**over)
    assert f[point] == 0.0
    assert f["fscore_filing"] == total


@pytest.mark.parametrize("point,over", [
    ("f_roa", {"net_income": np.nan}),
    ("f_cfo", {"cfo": np.nan}),
    ("f_droa", {"prev_net_income": np.nan}),
    ("f_accrual", {"net_income": np.nan}),
    ("f_dlever", {"prev_assets": np.nan}),
    ("f_dliquid", {"prev_liabilities_current": np.nan}),
    ("f_dmargin", {"gross_profit": np.nan}),
    ("f_dturn", {"prev_revenue": np.nan}),
])
def test_missing_inputs_score_zero(point, over):
    assert _feat(**over)[point] == 0.0


def test_missing_debt_counts_as_zero():
    assert _feat(lt_debt=np.nan)["f_dlever"] == 1.0          # 0/100 < 30/100
    assert _feat(prev_lt_debt=np.nan)["f_dlever"] == 0.0     # 20/100 > 0/100
    assert _feat(lt_debt=np.nan, prev_lt_debt=np.nan)["f_dlever"] == 0.0


# ── point in time, staleness, issuance point and R&D / market cap ────────────

def _records(rows) -> pd.DataFrame:
    out = []
    for i, r in enumerate(rows):
        base = {c: np.nan for c in ACCOUNTING_COLUMNS}
        base.update(accn=f"A{i}", form="10-K", shares_date=pd.Timestamp(r["filed"]) - pd.Timedelta(days=10),
                    shares=1e8, ticker="X")
        base.update(r)
        out.append(base)
    df = pd.DataFrame(out)
    for c in ("filed", "period_end", "shares_date"):
        df[c] = pd.to_datetime(df[c])
    return df


def _frames(records, issuance=0.0):
    dates = pd.bdate_range("2015-01-01", "2017-12-29")
    cols = ["X", "SPY"]
    adj = pd.DataFrame(10.0, index=dates, columns=cols)
    unadj = adj.copy()
    splits = pd.DataFrame(np.nan, index=dates, columns=cols)
    iss = pd.DataFrame(issuance, index=dates, columns=cols)
    return dates, build_accounting_frames(dates, cols, records, adj, unadj, splits, iss)


def test_point_in_time_and_staleness():
    rec = _records([{"filed": "2015-03-02", "period_end": "2014-12-31", "operating_income": 10.0,
                     "assets": 100.0, "rd": 50.0, "net_income": 5.0, "cfo": 6.0}])
    dates, fr = _frames(rec)
    cb = fr["cbop"]["X"]
    assert np.isnan(cb.loc["2015-03-02"])                     # filing day: not yet usable
    assert cb.loc["2015-03-03"] == pytest.approx(0.6)         # (10 + 50) / 100
    assert cb.loc["2016-08-31"] == pytest.approx(0.6)
    assert np.isnan(cb.loc["2016-09-06"])                     # older than 18 months
    # mcap = 1e8 shares x $10 = 1e9
    assert fr["rd_to_mcap"]["X"].loc["2015-03-03"] == pytest.approx(50.0 / 1e9)
    # ROA, CFO and CFO > NI points plus the issuance point
    assert fr["fscore"]["X"].loc["2015-03-03"] == 4.0
    assert np.isnan(fr["fscore"]["X"].loc["2015-03-02"])


def test_newer_filing_without_a_value_does_not_carry_the_old_one():
    rec = _records([
        {"filed": "2015-03-02", "period_end": "2014-12-31", "operating_income": 10.0, "assets": 100.0,
         "rd": 50.0},
        {"filed": "2016-03-01", "period_end": "2015-12-31", "assets": 100.0},
    ])
    _, fr = _frames(rec)
    assert fr["cbop"]["X"].loc["2016-02-29"] == pytest.approx(0.6)
    assert np.isnan(fr["cbop"]["X"].loc["2016-03-02"])
    assert np.isnan(fr["rd_to_mcap"]["X"].loc["2016-03-02"])


def test_issuance_point_and_rd_needs_positive_value():
    rec = _records([{"filed": "2015-03-02", "period_end": "2014-12-31", "operating_income": 10.0,
                     "assets": 100.0, "rd": 0.0}])
    _, fr = _frames(rec, issuance=0.05)
    assert fr["fscore"]["X"].loc["2015-03-03"] == 0.0          # no point when shares grew
    assert np.isnan(fr["rd_to_mcap"]["X"].loc["2015-03-03"])   # R&D must be > 0
    _, fr = _frames(rec, issuance=np.nan)
    assert fr["fscore"]["X"].loc["2015-03-03"] == 0.0          # missing issuance scores 0


# ── Piotroski book ───────────────────────────────────────────────────────────

def test_piotroski_book_value_filter_score_cap_and_spy():
    idx = pd.bdate_range("2020-01-01", periods=1)
    names = [f"S{i}" for i in range(10)]
    bm = pd.DataFrame([np.arange(10, dtype=float)], index=idx, columns=names)   # S7, S8, S9 = top 30%
    bm["SPY"] = np.nan
    fs = pd.DataFrame([[9, 9, 9, 9, 9, 9, 9, 8, 7, 9, 0]], index=idx, columns=[*names, "SPY"], dtype=float)
    valid = pd.DataFrame(True, index=idx, columns=[*names, "SPY"])
    valid["SPY"] = False
    w = piotroski_weights(bm, fs, valid).iloc[0]
    assert w["S7"] == pytest.approx(0.10) and w["S9"] == pytest.approx(0.10)   # capped at 10%
    assert w["S8"] == 0.0                                                      # F = 7
    assert (w[names[:7]] == 0).all()                                           # not cheap enough
    assert w["SPY"] == pytest.approx(0.80)
    # with more than ten picks the weight is 1/n and nothing is left for SPY
    bm2 = pd.DataFrame([np.arange(40, dtype=float)], index=idx, columns=[f"T{i}" for i in range(40)])
    fs2 = pd.DataFrame(9.0, index=idx, columns=bm2.columns)
    w2 = piotroski_weights(bm2, fs2, bm2.notna()).iloc[0]
    assert (w2 > 0).sum() == 12 and w2.sum() == pytest.approx(1.0)


def test_accounting_rebuild_does_not_refetch_company_facts(tmp_path, monkeypatch):
    """A refresh rebuilds the accounting records from company facts that the
    ``fundamentals`` refresh has just downloaded, instead of fetching them twice."""
    import data.sec_fundamentals as sf
    calls = []
    monkeypatch.setattr(sf, "SEC_CACHE", tmp_path)
    monkeypatch.setattr(sf, "ticker_to_cik", lambda refresh=False: {"AAA": 1})
    monkeypatch.setattr(sf, "fetch_companyfacts", lambda cik, refresh=False: calls.append(refresh))
    sf.load_accounting(["AAA"], refresh=True, refetch=False)
    sf.load_accounting(["AAA"], refresh=True)
    assert calls == [False, True]
