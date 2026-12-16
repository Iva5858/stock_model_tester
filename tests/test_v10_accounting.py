"""Offline tests for the v10 section B accounting signals (trials 210–213):
broad R&D, gross profitability, asset growth and accruals."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.sec_fundamentals import ACCOUNTING_COLUMNS, extract_accounting_records  # noqa: E402
from experiments.provider_fundamentals import (ACCOUNTING_V10_SIGNALS, accounting_features,  # noqa: E402
                                               accounting_pit, build_accounting_frames)
from strategy.library import get_strategy  # noqa: E402

A1, A2 = "0001-10-000001", "0001-11-000002"


def _f(end, val, accn, filed, start=None):
    d = {"end": end, "val": val, "accn": accn, "fy": int(filed[:4]), "fp": "FY", "form": "10-K",
         "filed": filed}
    if start:
        d["start"] = start
    return d


def _cf(gaap: dict) -> dict:
    return {"cik": 1, "entityName": "TEST", "facts": {"us-gaap": {k: {"units": {"USD": v}}
                                                                  for k, v in gaap.items()}}}

# ── formulas on hand-built point-in-time rows ────────────────────────────────

ROW = dict(assets=200.0, prev_assets=160.0, gross_profit=50.0, net_income=12.0, cfo=20.0)


def _feat(**over) -> pd.Series:
    row = {**ROW, **over}
    return accounting_features(pd.DataFrame([{"filed": pd.Timestamp("2015-02-20"), **row}])).iloc[0]


def test_formulas():
    f = _feat()
    assert f["gp_to_assets"] == pytest.approx(50 / 200)
    assert f["asset_growth"] == pytest.approx(200 / 160 - 1)
    assert f["accruals"] == pytest.approx((12 - 20) / 200)


def test_accruals_sign():
    assert _feat(net_income=30.0, cfo=10.0)["accruals"] == pytest.approx(0.1)   # earnings above cash
    assert _feat(net_income=-10.0, cfo=10.0)["accruals"] == pytest.approx(-0.1)


@pytest.mark.parametrize("signal,over", [
    ("gp_to_assets", {"gross_profit": np.nan}),
    ("gp_to_assets", {"assets": np.nan}),
    ("gp_to_assets", {"assets": 0.0}),
    ("asset_growth", {"assets": np.nan}),
    ("asset_growth", {"prev_assets": np.nan}),
    ("asset_growth", {"prev_assets": 0.0}),        # previous fiscal year must be > 0
    ("asset_growth", {"prev_assets": -5.0}),
    ("accruals", {"net_income": np.nan}),
    ("accruals", {"cfo": np.nan}),                  # no zero fill: all three required
    ("accruals", {"assets": np.nan}),
])
def test_required_inputs(signal, over):
    assert np.isnan(_feat(**over)[signal])


def test_gross_profit_fallback_and_previous_10k_assets():
    """GP falls back to revenue − cost of revenue; asset growth divides by the
    previous fiscal year's 10-K, not the comparative inside the newer one."""
    y10, y11 = ("2010-01-01", "2010-12-31"), ("2011-01-01", "2011-12-31")
    flow = lambda v, per, a, filed: _f(per[1], v, a, filed, start=per[0])  # noqa: E731
    cf = _cf({
        "Revenues": [flow(100.0, y10, A1, "2011-02-20"), flow(120.0, y11, A2, "2012-02-20")],
        "CostOfRevenue": [flow(60.0, y10, A1, "2011-02-20"), flow(66.0, y11, A2, "2012-02-20")],
        "Assets": [_f("2010-12-31", 200.0, A1, "2011-02-20"), _f("2011-12-31", 250.0, A2, "2012-02-20"),
                   _f("2010-12-31", 210.0, A2, "2012-02-20")],   # restated comparative: not used
        "NetIncomeLoss": [flow(10.0, y10, A1, "2011-02-20"), flow(15.0, y11, A2, "2012-02-20")],
        "NetCashProvidedByUsedInOperatingActivities": [flow(14.0, y10, A1, "2011-02-20"),
                                                       flow(10.0, y11, A2, "2012-02-20")],
    })
    feats = accounting_features(accounting_pit(extract_accounting_records(cf).assign(ticker="X")))
    feats = feats.set_index("filed")
    assert feats.loc["2011-02-20", "gp_to_assets"] == pytest.approx(40 / 200)
    assert np.isnan(feats.loc["2011-02-20", "asset_growth"])          # no previous 10-K
    assert feats.loc["2012-02-20", "gp_to_assets"] == pytest.approx(54 / 250)
    assert feats.loc["2012-02-20", "asset_growth"] == pytest.approx(250 / 200 - 1)
    assert feats.loc["2011-02-20", "accruals"] == pytest.approx((10 - 14) / 200)
    assert feats.loc["2012-02-20", "accruals"] == pytest.approx((15 - 10) / 250)


# ── point in time ────────────────────────────────────────────────────────────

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


def _frames(records):
    dates = pd.bdate_range("2015-01-01", "2018-12-31")
    cols = ["X", "SPY"]
    adj = pd.DataFrame(10.0, index=dates, columns=cols)
    splits = pd.DataFrame(np.nan, index=dates, columns=cols)
    iss = pd.DataFrame(0.0, index=dates, columns=cols)
    return build_accounting_frames(dates, cols, records, adj, adj.copy(), splits, iss)


def test_point_in_time_staleness_and_no_carry_over():
    rec = _records([
        {"filed": "2015-03-02", "period_end": "2014-12-31", "assets": 100.0, "gross_profit": 30.0,
         "net_income": 5.0, "cfo": 8.0},
        {"filed": "2016-03-01", "period_end": "2015-12-31", "assets": 120.0, "net_income": 6.0},
    ])
    fr = _frames(rec)
    gp, ag, ac = (fr[k]["X"] for k in ("gp_to_assets", "asset_growth", "accruals"))
    assert np.isnan(gp.loc["2015-03-02"]) and np.isnan(ac.loc["2015-03-02"])   # filing day: not usable
    assert gp.loc["2015-03-03"] == pytest.approx(0.3)
    assert ac.loc["2015-03-03"] == pytest.approx(-0.03)
    assert np.isnan(ag.loc["2015-03-03"])                      # first 10-K: no previous year
    assert gp.loc["2016-02-29"] == pytest.approx(0.3)
    # second 10-K: growth vs the first; GP and CFO not reported, so no carry-over
    assert np.isnan(ag.loc["2016-03-01"])
    assert ag.loc["2016-03-02"] == pytest.approx(0.2)
    assert np.isnan(gp.loc["2016-03-02"]) and np.isnan(ac.loc["2016-03-02"])
    assert ag.loc["2017-08-31"] == pytest.approx(0.2)
    assert np.isnan(ag.loc["2017-09-05"])                      # older than 18 months
    assert set(ACCOUNTING_V10_SIGNALS) <= set(fr)


# ── books: direction and size ────────────────────────────────────────────────

class _Panel:
    def __init__(self, close):
        self.close = close


def _book_weights(name, frame_name, monkeypatch, n=100):
    import strategy.library.accounting as acc_mod
    idx = pd.bdate_range("2020-01-01", "2020-03-31")
    names = [f"S{i:03d}" for i in range(n)]
    close = pd.DataFrame(10.0, index=idx, columns=[*names, "SPY"])
    valid = pd.DataFrame(True, index=idx, columns=close.columns)
    valid["SPY"] = False
    monkeypatch.setattr(acc_mod, "eligible", lambda panel: valid)
    monkeypatch.setattr(acc_mod, "without", lambda v: v)
    vals = pd.DataFrame(np.tile(np.arange(n, dtype=float) - 10.0, (len(idx), 1)), index=idx, columns=names)
    vals["SPY"] = np.nan
    sig = get_strategy(name)().generate(_Panel(close), {"accounting": {frame_name: vals}})
    return sig.targets.dropna(how="all").iloc[0]


@pytest.mark.parametrize("name,frame,picked", [
    ("gross_profitability", "gp_to_assets", range(90, 100)),     # top decile
    ("asset_growth", "asset_growth", range(0, 10)),              # bottom decile: lowest growth
    ("low_accruals", "accruals", range(0, 10)),                  # bottom decile: lowest accruals
    ("rd_broad", "rd_to_mcap", range(82, 100)),                  # top quintile of the 89 with R&D > 0
])
def test_book_direction(name, frame, picked, monkeypatch):
    w = _book_weights(name, frame, monkeypatch)
    held = sorted(int(c[1:]) for c in w[w > 0].index)
    assert held == list(picked)
    assert w.sum() == pytest.approx(1.0)
    assert w["SPY"] == 0.0
