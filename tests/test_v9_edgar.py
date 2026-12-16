"""Offline tests for the v9 SEC EDGAR filing-event providers and strategies
(trials 192-195): event-session timing, form / item detection, the
earnings-delay expected-date rules and the 10-K size-change score."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from experiments.provider_edgar_events import (delay_states, earnings_delay_frames,  # noqa: E402
                                               event_frame, event_positions, late_filings,
                                               restatement_filings, size_change_frame)
from strategy.library import get_strategy  # noqa: E402
from strategy.library.archive.edgar_events import hedged_slot_book  # noqa: E402

IDX = pd.bdate_range("2010-01-04", "2012-12-31")


def filing(ticker, form, accepted, items="", size=1000.0, filing_date=None):
    acc = pd.Timestamp(accepted)
    return {"ticker": ticker, "cik": 1, "form": form, "items": items,
            "accessionNumber": f"{ticker}-{form}-{accepted}",
            "filingDate": pd.Timestamp(filing_date) if filing_date else acc.normalize(),
            "reportDate": pd.NaT, "accepted_et": acc, "size": size}


def frame(rows):
    return pd.DataFrame(rows)


# ── event-session timing ─────────────────────────────────────────────────────

def test_event_session_before_and_after_close():
    df = frame([filing("A", "8-K", "2010-03-03 09:15"),    # Wednesday, before the close -> same day
                filing("A", "8-K", "2010-03-03 16:05"),    # after the close -> Thursday
                filing("A", "8-K", "2010-03-06 10:00"),    # Saturday -> Monday
                filing("A", "8-K", "2010-03-05 15:59:59")])  # Friday before close -> Friday
    pos = event_positions(df, IDX)
    assert list(IDX[pos].strftime("%Y-%m-%d")) == ["2010-03-03", "2010-03-04", "2010-03-08", "2010-03-05"]


def test_event_session_unknown_time_goes_to_next_session():
    # EDGAR stores 00:00 Eastern when no acceptance time exists (pre-2002)
    df = frame([filing("A", "NT 10-K", "2010-03-03 00:00:00")])
    assert IDX[event_positions(df, IDX)[0]] == pd.Timestamp("2010-03-04")


def test_event_session_outside_panel_is_dropped():
    df = frame([filing("A", "8-K", "2009-06-01 10:00"), filing("A", "8-K", "2013-06-01 10:00")])
    assert list(event_positions(df, IDX)) == [-1, -1]


# ── 4.02 and NT detection ────────────────────────────────────────────────────

def test_restatement_detection_items_and_forms():
    df = frame([filing("A", "8-K", "2010-03-03 09:00", items="4.02,9.01"),
                filing("B", "8-K/A", "2010-03-03 09:00", items="2.02, 4.02"),
                filing("C", "8-K", "2010-03-03 09:00", items="2.02,9.01"),
                filing("D", "10-K", "2010-03-03 09:00", items="4.02"),
                filing("E", "8-K", "2010-03-03 09:00", items="14.02")])
    assert sorted(restatement_filings(df)["ticker"]) == ["A", "B"]


def test_late_filer_forms():
    df = frame([filing("A", "NT 10-K", "2010-03-03 09:00"), filing("B", "NT 10-Q", "2010-03-03 09:00"),
                filing("C", "NT 11-K", "2010-03-03 09:00"), filing("D", "10-K", "2010-03-03 09:00")])
    assert sorted(late_filings(df)["ticker"]) == ["A", "B"]


def test_event_frame_places_events_on_their_session():
    df = frame([filing("A", "NT 10-Q", "2010-03-03 17:00"), filing("Z", "NT 10-Q", "2010-03-03 10:00")])
    f, kept = event_frame(df, IDX, ["A", "B"])
    assert f["A"].dropna().index.tolist() == [pd.Timestamp("2010-03-04")]
    assert f["B"].isna().all() and len(kept) == 1   # Z is not a panel column


# ── earnings delay ───────────────────────────────────────────────────────────

def _pos(dates):
    return np.array([IDX.get_loc(pd.Timestamp(d)) for d in dates])


def test_delay_early_needs_prior_release_350_to_380_days():
    # 2010-03-01 + 364 = 2011-02-28; release on 2011-02-21 is 7 days early
    early, _ = delay_states(_pos(["2010-03-01", "2011-02-21"]), IDX)
    assert early == {IDX.get_loc(pd.Timestamp("2011-02-21")): 7.0}
    # 4 days early: not early
    early, _ = delay_states(_pos(["2010-03-01", "2011-02-24"]), IDX)
    assert early == {}
    # 20 days early is 344 days after the prior release: no expected date
    early, _ = delay_states(_pos(["2010-03-01", "2011-02-08"]), IDX)
    assert early == {}


def test_delay_late_trigger_and_cancel():
    # expected 2011-02-28 (a Monday session): 5th session after it is 2011-03-07
    _, late = delay_states(_pos(["2010-03-01"]), IDX)
    assert [IDX[p] for p in late] == [pd.Timestamp("2011-03-07")]
    # a release on or before the trigger session (after expected - 30 days) cancels it
    _, late = delay_states(_pos(["2010-03-01", "2011-03-07"]), IDX)
    assert [IDX[p] for p in late] == [pd.Timestamp("2012-03-12")]   # only the 2011 release's own
    _, late = delay_states(_pos(["2010-03-01", "2011-02-01"]), IDX)   # 2011-02-01 >= 2011-01-29
    assert pd.Timestamp("2011-03-07") not in [IDX[p] for p in late]
    # a release before expected - 30 days does not cancel it
    _, late = delay_states(_pos(["2010-03-01", "2011-01-20"]), IDX)
    assert pd.Timestamp("2011-03-07") in [IDX[p] for p in late]


def test_delay_late_trigger_when_expected_date_is_not_a_session():
    # expected 2011-02-28 is missing from this index (a holiday): sessions after it are
    # Mar 1, 2, 3, 4, 7 -> trigger on 2011-03-07
    idx = IDX.drop(pd.Timestamp("2011-02-28"))
    _, late = delay_states(np.array([idx.get_loc(pd.Timestamp("2010-03-01"))]), idx)
    assert [idx[p] for p in late] == [pd.Timestamp("2011-03-07")]


def test_earnings_delay_frames_dedup_and_8k_only():
    rows = [filing("A", "8-K", "2010-03-01 08:00", items="2.02,9.01"),
            filing("A", "8-K/A", "2010-03-03 08:00", items="2.02"),        # same release (dedup)
            filing("A", "10-Q", "2010-03-02 08:00", items="2.02"),         # wrong form
            filing("A", "8-K", "2011-02-21 08:00", items="2.02")]
    fr = earnings_delay_frames(frame(rows), IDX, ["A"])
    assert fr["report"]["A"].notna().sum() == 2
    assert fr["early"]["A"].dropna().to_dict() == {pd.Timestamp("2011-02-21"): 7.0}


def _delay_panel():
    idx = pd.bdate_range("2011-01-03", periods=400)
    cols = ["A", "B", "SPY"]
    close = pd.DataFrame(100.0, index=idx, columns=cols)
    member = pd.DataFrame(True, index=idx, columns=cols)
    member["SPY"] = False

    class P:
        pass
    p = P()
    p.close, p.membership, p.volume = close, member, close * 0 + 1e6
    p.open, p.sectors, p.rf_daily = close, {}, None
    return p


def test_earnings_delay_strategy_40_session_cap_and_exit_on_report():
    p = _delay_panel()
    idx = p.close.index
    nan = pd.DataFrame(np.nan, index=idx, columns=p.close.columns)
    late, report, early = nan.copy(), nan.copy(), nan.copy()
    late.iloc[300, 0] = 1.0                       # A late at row 300, never reports
    late.iloc[300, 1] = 1.0                       # B late at row 300, reports at row 310
    report.iloc[310, 1] = 1.0
    early.iloc[320, 1] = 6.0                      # B released early -> long from 320
    sig = get_strategy("earnings_delay")().generate(
        p, {"earnings_delay": {"late": late, "report": report, "early": early}})
    w = sig.targets.ffill().fillna(0.0)
    assert w["A"].iloc[299] == 0 and w["A"].iloc[300] == pytest.approx(-0.05)
    assert w["A"].iloc[339] == pytest.approx(-0.05) and w["A"].iloc[340] == 0   # 40 sessions
    assert w["B"].iloc[309] == pytest.approx(-0.05) and w["B"].iloc[310] == 0   # reported
    assert w["B"].iloc[320] == pytest.approx(0.05) and w["B"].iloc[360] == 0
    assert np.allclose(w.sum(axis=1), 0.0)                                      # SPY hedge


def test_hedged_slot_book_rows_only_on_change():
    idx = pd.bdate_range("2020-01-01", periods=4)
    short = pd.DataFrame({"A": [False, True, True, False], "SPY": False}, index=idx)
    w = hedged_slot_book(short & False, short, 0.05)
    assert w.iloc[2].isna().all()
    assert w.loc[idx[1], "A"] == -0.05 and w.loc[idx[1], "SPY"] == 0.05
    assert w.loc[idx[3]].abs().sum() == 0


# ── 10-K size change ─────────────────────────────────────────────────────────

def test_size_change_score_and_12_month_validity():
    rows = [filing("A", "10-K", "2009-03-02 10:00", size=1000.0),     # before the panel: no score
            filing("A", "10-K/A", "2010-01-15 10:00", size=9e9),      # amendment ignored
            filing("A", "10-K", "2010-03-02 17:30", size=2000.0),     # after close -> 2010-03-03
            filing("B", "10-K", "2010-03-02 10:00", size=500.0)]      # no predecessor
    f, ev = size_change_frame(frame(rows), IDX, ["A", "B"])
    a = f["A"]
    assert np.isnan(a.loc["2010-03-02"])
    assert a.loc["2010-03-03"] == pytest.approx(np.log(2.0))
    assert a.loc["2011-03-02"] == pytest.approx(np.log(2.0))
    assert np.isnan(a.loc["2011-03-03"])                               # 12 months later
    assert f["B"].isna().all()


def test_size_change_uses_previous_10k_and_replaces_score():
    rows = [filing("A", "10-K", "2010-03-02 10:00", size=1000.0),
            filing("A", "10-K", "2011-03-01 10:00", size=500.0),
            filing("A", "10-K405", "2012-02-28 10:00", size=500.0)]
    f, _ = size_change_frame(frame(rows), IDX, ["A"])
    assert f["A"].loc["2011-03-01"] == pytest.approx(np.log(2.0))
    assert f["A"].loc["2012-02-28"] == pytest.approx(0.0)


def test_size_change_prepanel_10k_counts_toward_validity():
    rows = [filing("A", "10-K", "2009-03-02 10:00", size=1000.0),
            filing("A", "10-K", "2009-12-01 10:00", size=3000.0)]
    f, _ = size_change_frame(frame(rows), IDX, ["A"])
    assert f["A"].loc["2010-01-04"] == pytest.approx(np.log(3.0))
    assert np.isnan(f["A"].loc["2010-12-02"])


# ── point-in-time ticker -> CIK segments ─────────────────────────────────────

def test_cik_segments_reorganisation_and_stray_symbols():
    from data.sec_filings import cik_segments

    ts = pd.Timestamp
    counts = pd.DataFrame([
        {"cik": 10, "year": 2006, "n": 50, "first": ts("2006-01-05")},
        {"cik": 10, "year": 2018, "n": 40, "first": ts("2006-01-05")},
        {"cik": 10, "year": 2012, "n": 30, "first": ts("2006-01-05")},
        {"cik": 99, "year": 2012, "n": 2, "first": ts("2012-03-01")},   # stray: never dominant
        {"cik": 20, "year": 2019, "n": 30, "first": ts("2019-04-12")},
        {"cik": 10, "year": 2019, "n": 5, "first": ts("2006-01-05")},
    ])
    segs = cik_segments(counts, current_cik=20, current_first=ts("2019-03-01"))
    assert segs == [(10, None), (20, ts("2019-04-12"))]
    # today's CIK with no insider rows, started after the others -> appended
    segs = cik_segments(counts, current_cik=30, current_first=ts("2026-07-01"))
    assert segs[-1] == (30, ts("2026-07-01"))
    # an older, unrelated owner of a reused ticker is not appended
    assert cik_segments(counts, current_cik=40, current_first=ts("1996-01-01"))[-1][0] == 20
    # no insider data: today's map alone
    assert cik_segments(pd.DataFrame(), current_cik=7, current_first=None) == [(7, None)]
