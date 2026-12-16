"""Offline tests for the SEC insider parser, routine classification and the
point-in-time insider signal (no network)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from data import sec_insider  # noqa: E402
from experiments.provider_insider import (count_active_insiders, insider_buys,  # noqa: E402
                                          opportunistic_events, routine_flags)
from strategy.library import get_strategy  # noqa: E402


def _raw_tables():
    sub = pd.DataFrame({
        "ACCESSION_NUMBER": ["A1", "A2", "A3"],
        "FILING_DATE": ["31-MAR-2010", "01-APR-2010", "02-APR-2010"],
        "DOCUMENT_TYPE": ["4", "4", "4/A"],
        "ISSUERCIK": ["0000000010", "0000000020", "0000000010"],
        "ISSUERTRADINGSYMBOL": ["aaa", "BRK.B", "AAA"],
    })
    own = pd.DataFrame({
        "ACCESSION_NUMBER": ["A1", "A1", "A2", "A3"],
        "RPTOWNERCIK": ["0000000100", "0000000101", "0000000102", "0000000100"],
        "RPTOWNER_RELATIONSHIP": ["Director,Officer", "TenPercentOwner", "OfficerOther", "Director"],
    })
    tr = pd.DataFrame({
        "ACCESSION_NUMBER": ["A1", "A2", "A2", "A3"],
        "TRANS_DATE": ["29-MAR-2010", "30-MAR-2010", "30-MAR-2010", "29-MAR-2010"],
        "TRANS_CODE": ["P", "S", "M", "P"],
        "TRANS_ACQUIRED_DISP_CD": ["A", "D", "A", "A"],
        "TRANS_SHARES": ["100", "50.5", "10", "100"],
        "TRANS_PRICEPERSHARE": ["8.5", "", "1", "8.5"],
    })
    return sub, own, tr


def test_parse_tables_joins_and_filters():
    out = sec_insider.parse_tables(*_raw_tables())
    # option exercise (M) dropped; A1 has two owners -> two rows
    assert sorted(out["trans_code"]) == ["P", "P", "P", "S"]
    a1 = out[out["accession"] == "A1"].set_index("owner_cik")
    assert a1.loc[100, "is_director"] and a1.loc[100, "is_officer"]
    assert a1.loc[101, "is_ten_pct"] and not a1.loc[101, "is_officer"]
    assert out.loc[out["accession"] == "A2", "is_officer"].all()
    assert out["filing_date"].iloc[0] == pd.Timestamp("2010-03-31")
    assert out["issuer_symbol"].iloc[0] == "AAA"
    assert np.isnan(out.loc[out["accession"] == "A2", "price"]).all()


def test_ticker_normalisation_and_mapping():
    assert sec_insider.normalize_ticker("brk.b") == "BRK-B"
    assert sec_insider.normalize_ticker("BF/B") == "BF-B"
    ct = pd.DataFrame({"cik": [10, 20, 20, 30], "ticker": ["AAA", "BRK-A", "BRK-B", "OLD"], "rank": [0, 0, 1, 0]})
    tx = pd.DataFrame({"issuer_cik": [10, 20, 99, 98], "issuer_symbol": ["XYZ", "BRK.B", "OLD", "NEW"]})
    m = sec_insider.map_issuers(tx, ct, allowed={"AAA", "BRK-A", "BRK-B", "OLD", "NEW"})
    assert list(m) == ["AAA", "BRK-B", None, "NEW"]  # OLD belongs to CIK 30, not 99


def _tx(rows):
    df = pd.DataFrame(rows, columns=["owner_cik", "issuer_cik", "trans_date", "filing_date",
                                     "doc_type", "is_officer", "is_director", "is_ten_pct"])
    df["trans_date"] = pd.to_datetime(df["trans_date"])
    df["filing_date"] = pd.to_datetime(df["filing_date"])
    df["trans_code"], df["acq_disp"], df["is_other"] = "P", "A", False
    df["issuer_symbol"] = "AAA"
    return df


def test_routine_classification_uses_same_month_three_prior_years():
    rows = [
        # insider 1 buys every March 2007-2009 -> routine in 2010
        (1, 10, "2007-03-10", "2007-03-12", "4", True, False, False),
        (1, 10, "2008-03-10", "2008-03-12", "4", True, False, False),
        (1, 10, "2009-03-10", "2009-03-12", "4", True, False, False),
        (1, 10, "2010-06-10", "2010-06-12", "4", True, False, False),
        # insider 2: different months each year -> opportunistic
        (2, 10, "2007-03-10", "2007-03-12", "4", False, True, False),
        (2, 10, "2008-04-10", "2008-04-12", "4", False, True, False),
        (2, 10, "2009-05-10", "2009-05-12", "4", False, True, False),
        (2, 10, "2010-06-10", "2010-06-12", "4", False, True, False),
        # insider 3: March 2007-2009, but the 2009 trade was filed late (after
        # the 2010 purchase's filing) -> not known yet -> opportunistic
        (3, 10, "2007-03-10", "2007-03-12", "4", True, False, False),
        (3, 10, "2008-03-10", "2008-03-12", "4", True, False, False),
        (3, 10, "2009-03-10", "2010-08-01", "4", True, False, False),
        (3, 10, "2010-06-10", "2010-06-12", "4", True, False, False),
        # pure 10% owner never enters the event set
        (4, 10, "2010-06-10", "2010-06-12", "4", False, False, True),
    ]
    tx = _tx(rows)
    ev = opportunistic_events(tx)
    assert 4 not in set(ev["owner_cik"])
    e2010 = ev[ev["trans_date"].dt.year == 2010].set_index("owner_cik")["routine"]
    assert e2010.loc[1] and not e2010.loc[2] and not e2010.loc[3]
    # earlier years cannot be routine (not enough history)
    assert not ev.loc[ev["trans_date"].dt.year < 2010, "routine"].any()
    # flags only look at filings before the event's own filing date
    hist = tx[tx["owner_cik"] == 1]
    assert routine_flags(hist.iloc[[3]], hist.iloc[:3]).iloc[0]
    assert not routine_flags(hist.iloc[[3]], hist.iloc[:2]).iloc[0]


def test_count_is_point_in_time_and_distinct():
    idx = pd.bdate_range("2010-03-01", "2010-08-31")
    ev = pd.DataFrame({"ticker": ["AAA", "AAA", "AAA", "BBB"], "owner_cik": [1, 1, 2, 3],
                       "filing_date": pd.to_datetime(["2010-03-10", "2010-03-20", "2010-04-05", "2010-03-10"])})
    c = count_active_insiders(ev, idx, ["AAA", "BBB", "CCC"], months=3)
    assert c.loc["2010-03-10", "AAA"] == 0          # filing day itself: not yet usable
    assert c.loc["2010-03-11", "AAA"] == 1          # first session after
    assert c.loc["2010-03-22", "AAA"] == 1          # same insider twice counts once
    assert c.loc["2010-04-06", "AAA"] == 2
    assert c.loc["2010-06-10", "BBB"] == 1          # 3 months after 3-10 still in window
    assert c.loc["2010-06-11", "BBB"] == 0
    assert c.loc["2010-06-18", "AAA"] == 2          # insider 1 kept alive by 3-20 filing
    assert c.loc["2010-06-21", "AAA"] == 1
    assert (c["CCC"] == 0).all()
    # truncating the calendar never changes past values
    c2 = count_active_insiders(ev, idx[idx <= "2010-04-01"], ["AAA", "BBB", "CCC"])
    pd.testing.assert_frame_equal(c.loc[:"2010-04-01"], c2)


def test_provider_and_strategy_offline():
    idx = pd.bdate_range("2009-01-01", "2010-12-31")
    cols = ["AAA", "BBB", "SPY"]

    class P:
        close = pd.DataFrame(100.0, index=idx, columns=cols)
        membership = pd.DataFrame(True, index=idx, columns=cols)

    rows = [(1, 10, "2010-06-10", "2010-06-12", "4", True, False, False)]
    tx = _tx(rows)
    ct = pd.DataFrame({"cik": [10], "ticker": ["AAA"], "rank": [0]})
    sig, diag = insider_buys(P, transactions=tx, cik_tickers=ct)
    assert sig.loc["2010-06-14", "AAA"] == 1 and sig.loc["2010-06-11", "AAA"] == 0
    assert diag["share_panel_tickers_matched"] == 0.5

    class Panel(P):
        volume = pd.DataFrame(1e6, index=idx, columns=cols)
        sectors = {}
        rf_daily = None

    targets = get_strategy("insider_cluster")().generate(Panel, {"insider_buys": sig}).targets
    row = targets.loc["2010-07-01"]
    assert np.isclose(row["AAA"], 0.10) and np.isclose(row["SPY"], 0.90) and row["BBB"] == 0
