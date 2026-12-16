"""Offline tests for the v10 SEC EDGAR event rules (trials 214-216): the CFO
departure text rule, HTML stripping, comment-letter timing, the membership
filter, the earnings-premium windows and the slot cap."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.edgar_text import (cfo_stems, cfo_windows, doc_url, is_cfo_departure,  # noqa: E402
                             strip_html, submission_document)
from experiments.provider_edgar_v10 import (comment_letter_frame, departure_filings,  # noqa: E402
                                            member_on, release_frame)
from strategy.library import get_strategy  # noqa: E402
from strategy.library.archive.edgar_v10 import premium_distance, premium_windows, prior_release  # noqa: E402

IDX = pd.bdate_range("2010-01-04", "2012-12-31")


def filing(ticker, form, accepted, items="", filing_date=None, acc=None):
    a = pd.Timestamp(accepted)
    return {"ticker": ticker, "cik": 1, "form": form, "items": items,
            "accessionNumber": acc or f"{ticker}-{form}-{accepted}",
            "filingDate": pd.Timestamp(filing_date) if filing_date else a.normalize(),
            "reportDate": pd.NaT, "accepted_et": a, "size": 1000.0}


# ── CFO departure text rule (trial 214) ──────────────────────────────────────

RESIGN = ("Item 5.02 Departure of Directors or Certain Officers. On March 3, 2015, John Smith "
          "notified Acme Corp. of his decision to resign as Executive Vice President and Chief "
          "Financial Officer, effective March 31, 2015, to pursue other opportunities.")
APPOINT = ("Item 5.02 Departure of Directors or Certain Officers; Election of Directors; Appointment "
           "of Certain Officers; Compensatory Arrangements of Certain Officers. On March 3, 2015, the Board of Directors appointed Jane "
           "Doe as Executive Vice President and Chief Financial Officer of the Company, effective "
           "April 1, 2015. Ms. Doe, 47, previously served as Treasurer of the Company.")
RETIRE = ("On May 1, 2019, the Company announced that Robert Roe, Senior Vice President and "
          "Principal Financial Officer, intends to retire from the Company at the end of the year.")
STEP_DOWN = ("Ms. Lee will step down from her role as Chief Financial Officer on June 30, and "
             "will remain with the company as an advisor.")


def test_resignation_is_a_departure():
    assert is_cfo_departure(RESIGN)
    assert cfo_stems(RESIGN) == {"resign"}
    assert is_cfo_departure(STEP_DOWN.upper())          # case-insensitive


def test_appointment_only_is_not_a_departure():
    # the item caption's "Departure" is masked, as is the pre-2006 caption
    assert not is_cfo_departure(APPOINT)
    assert not is_cfo_departure("Item 5.02. Departure of Directors or Principal Officers; Election of "
                                "Directors; Appointment of Principal Officers. Mary Major was named "
                                "Chief Financial Officer.")
    assert is_cfo_departure("Item 5.02 Departure of Directors or Certain Officers. The Chief Financial "
                            "Officer will depart on May 1.")


def test_retirement_counts():
    assert is_cfo_departure(RETIRE)
    assert cfo_stems(RETIRE) == {"retire"}


def test_phrase_far_from_stem_is_not_a_departure():
    far = "Mr. Smith resigned as a director. " + "x" * 201 + " The Chief Financial Officer signed."
    assert not is_cfo_departure(far)
    near = "Mr. Smith resigned as a director. " + "x" * 150 + " The Chief Financial Officer signed."
    assert is_cfo_departure(near)
    # the stem may also follow the phrase
    after = "The Chief Financial Officer, " + "y" * 196 + " resigned."
    assert is_cfo_departure(after)
    assert not is_cfo_departure("The Chief Financial Officer, " + "y" * 205 + " resigned.")


def test_stem_must_start_a_word():
    txt = "The Chief Financial Officer's determination of fair value was approved."
    assert not is_cfo_departure(txt)                      # "determination" is not "terminat"
    assert is_cfo_departure("termination of the Chief Financial Officer")


def test_windows_give_the_same_answer_as_the_full_text():
    rng = np.random.default_rng(0)
    filler = lambda n: " ".join("lorem" for _ in range(n))  # noqa: E731
    for k in range(30):
        parts = [filler(int(rng.integers(0, 120))) for _ in range(6)]
        parts[int(rng.integers(0, 6))] += " chief financial officer "
        parts[int(rng.integers(0, 6))] += " resigned "
        if k % 3 == 0:
            parts[int(rng.integers(0, 6))] += " Principal Financial Officer "
        text = " ".join(parts)
        ws = cfo_windows(text)
        assert any(is_cfo_departure(w) for w in ws) == is_cfo_departure(text)


# ── HTML ──────────────────────────────────────────────────────────────────────

def test_strip_html():
    raw = ("<html><head><style>p {color: red}</style><script>var x = 'resign';</script></head>"
           "<body><!-- chief financial officer --><p>Chief&nbsp;Financial <b>Officer</b></p>"
           "<p>will&#160;resign &amp; leave</p>\n\n<div>  done </div></body></html>")
    assert strip_html(raw) == "Chief Financial Officer will resign & leave done"


def test_submission_document_and_url():
    raw = ("<SEC-HEADER>x</SEC-HEADER><DOCUMENT><TYPE>8-K<FILENAME>d1_8k.htm<TEXT>body 8k</TEXT>"
           "</DOCUMENT><DOCUMENT><TYPE>EX-99.1<FILENAME>ex99.htm<TEXT>press</TEXT></DOCUMENT>")
    assert "body 8k" in submission_document(raw, "d1_8k.htm")
    assert "press" in submission_document(raw, "EX99.HTM")
    assert "body 8k" in submission_document(raw, "missing.htm")
    assert doc_url(7084, "0001193125-12-164489", "d.htm") == \
        "https://www.sec.gov/Archives/edgar/data/7084/000119312512164489/d.htm"


# ── membership and timing ───────────────────────────────────────────────────

def _membership(cols=("A", "B", "SPY")):
    m = pd.DataFrame(True, index=IDX, columns=list(cols))
    m.loc[:"2011-06-30", "B"] = False          # B joins on 2011-07-01
    m["SPY"] = False
    return m


def test_member_on_uses_last_session_at_or_before_the_date():
    m = _membership()
    t = pd.Series(["B", "B", "B", "A", "Z"])
    d = pd.Series(pd.to_datetime(["2011-06-30", "2011-07-01", "2011-07-03", "2009-01-01", "2011-01-03"]))
    assert member_on(m, t, d).tolist() == [False, True, True, False, False]


def test_departure_filings_item_form_and_membership():
    m = _membership()
    rows = [filing("A", "8-K", "2011-03-03 09:00", items="5.02,9.01"),
            filing("A", "8-K/A", "2011-03-04 09:00", items="5.02"),
            filing("A", "8-K", "2011-03-05 09:00", items="5.03"),
            filing("A", "10-Q", "2011-03-06 09:00", items="5.02"),
            filing("B", "8-K", "2011-05-02 09:00", items="5.02"),          # not yet a member
            filing("B", "8-K", "2011-07-05 09:00", items="5.02")]
    f = departure_filings(pd.DataFrame(rows), m)
    assert f["filingDate"].dt.strftime("%m-%d").tolist() == ["03-03", "03-04", "07-05"]


def test_comment_letter_session_after_filing_date():
    m = _membership()
    rows = [filing("A", "UPLOAD", "2011-03-02 09:00"),                    # Wed -> Thu
            filing("A", "UPLOAD", "2011-03-04 17:00"),                    # Fri -> Mon
            filing("A", "CORRESP", "2011-03-09 09:00"),                   # company reply: ignored
            filing("B", "UPLOAD", "2011-06-30 09:00"),                    # event 07-01: member
            filing("B", "UPLOAD", "2011-06-28 09:00"),                    # event 06-29: not a member
            filing("A", "UPLOAD", "2009-12-31 09:00")]                    # before the panel
    f, kept = comment_letter_frame(pd.DataFrame(rows), m)
    assert f["A"].dropna().index.strftime("%Y-%m-%d").tolist() == ["2011-03-03", "2011-03-07"]
    assert f["B"].dropna().index.strftime("%Y-%m-%d").tolist() == ["2011-07-01"]
    assert len(kept) == 3 and f["SPY"].isna().all()


def test_release_frame_dedups_and_uses_acceptance_time():
    rows = [filing("A", "8-K", "2011-02-01 16:30", items="2.02"),          # after close -> 02-02
            filing("A", "8-K/A", "2011-02-03 08:00", items="2.02"),         # same release
            filing("A", "8-K", "2011-05-02 08:00", items="2.02,9.01")]
    f = release_frame(pd.DataFrame(rows), IDX, ["A"])
    assert f["A"].dropna().index.strftime("%m-%d").tolist() == ["02-02", "05-02"]


# ── earnings premium windows (trial 216) ──────────────────────────────────────

def _pos(*dates):
    return np.array([IDX.get_loc(pd.Timestamp(d)) for d in dates])


def test_prior_release_closest_to_364_days():
    day = pd.DatetimeIndex(["2010-02-01", "2010-05-03", "2011-01-25", "2011-01-31",
                            "2011-05-02"]).values.astype("datetime64[D]").astype(np.int64)
    assert prior_release(day).tolist() == [-1, -1, 0, 0, 1]


def test_window_entry_10_before_expected_exit_1_after_release():
    pos = _pos("2010-02-02", "2011-02-03")       # expected 2011-02-01; released 2 days late
    first, last, e = premium_windows(pos, IDX, 10, 1, 5)[0]
    assert IDX[e] == pd.Timestamp("2011-02-01")
    assert IDX[first] == pd.Timestamp("2011-01-18")              # 10 sessions before
    assert IDX[last] == pd.Timestamp("2011-02-04")               # 1 session after the release


def test_window_without_release_ends_5_after_expected():
    pos = _pos("2010-02-02")
    (first, last, e), = premium_windows(pos, IDX, 10, 1, 5)
    assert IDX[e] == pd.Timestamp("2011-02-01") and IDX[last] == pd.Timestamp("2011-02-08")


def test_release_after_the_wait_does_not_extend_the_window():
    pos = _pos("2010-02-02", "2011-02-15")       # 10 sessions after expected
    w = premium_windows(pos, IDX, 10, 1, 5)[0]
    assert IDX[w[1]] == pd.Timestamp("2011-02-08")


def test_release_outside_350_380_days_is_not_the_actual_release():
    # 343 days later: not matched to the prior-year release (v9 rule), so the
    # window runs to E + 5 (logged under Deviations)
    pos = _pos("2010-02-02", "2011-01-11")
    first, last, e = premium_windows(pos, IDX, 10, 1, 5)[0]
    assert IDX[first] == pd.Timestamp("2011-01-18") and IDX[last] == pd.Timestamp("2011-02-08")


def test_expected_date_on_a_holiday_uses_next_session():
    idx = IDX.drop(pd.Timestamp("2011-02-01"))
    pos = np.array([idx.get_loc(pd.Timestamp("2010-02-02"))])
    first, last, e = premium_windows(pos, idx, 10, 1, 5)[0]
    assert idx[e] == pd.Timestamp("2011-02-02") and idx[first] == pd.Timestamp("2011-01-18")


def test_premium_distance_and_truncation():
    rep = pd.DataFrame(np.nan, index=IDX, columns=["A"])
    rep.loc["2010-02-02", "A"] = 1.0
    d = premium_distance(rep, 10, 1, 5)["A"]
    assert d.loc["2011-01-18"] == 10 and d.loc["2011-02-01"] == 0 and d.loc["2011-02-08"] == 5
    assert np.isnan(d.loc["2011-01-14"]) and np.isnan(d.loc["2011-02-09"])
    # a panel cut inside the window gives the same values up to the cut
    cut = IDX.get_loc(pd.Timestamp("2011-01-25"))
    d2 = premium_distance(rep.iloc[:cut + 1], 10, 1, 5)["A"]
    pd.testing.assert_series_equal(d.iloc[:cut + 1], d2)


# ── strategies ────────────────────────────────────────────────────────────────

def _panel(cols=("A", "B", "C", "SPY")):
    idx = pd.bdate_range("2010-01-04", periods=700)
    close = pd.DataFrame(100.0, index=idx, columns=list(cols))
    member = pd.DataFrame(True, index=idx, columns=list(cols))
    member["SPY"] = False

    class P:
        pass
    p = P()
    p.close, p.membership, p.volume = close, member, close * 0 + 1e6
    p.open, p.sectors, p.rf_daily = close, {}, None
    return p


def test_earnings_premium_slot_cap_nearest_expected_first():
    p = _panel()
    idx = p.close.index
    rep = pd.DataFrame(np.nan, index=idx, columns=p.close.columns)
    rep.iloc[260, 0] = 1.0           # A: expected about 260 sessions later
    rep.iloc[262, 1] = 1.0           # B: two sessions later than A
    rep.iloc[262, 2] = 1.0           # C: same as B -> ticker order breaks the tie
    sig = get_strategy("earnings_premium")(max_names=2).generate(p, {"earnings_releases": rep})
    w = sig.targets.ffill().fillna(0.0)
    e_a = premium_windows(np.array([260]), idx, 10, 1, 5)[0][2]
    e_b = premium_windows(np.array([262]), idx, 10, 1, 5)[0][2]
    assert w["A"].iloc[e_a - 11] == 0 and w["A"].iloc[e_a - 10] == pytest.approx(0.05)
    t = e_a                                # A at distance 0, B and C at e_b - e_a
    assert w.iloc[t][["A", "B", "C"]].tolist() == pytest.approx([0.05, 0.05, 0.0])
    t = e_b                                # B, C at 0; A at e_b - e_a -> A dropped
    assert w.iloc[t][["A", "B", "C"]].tolist() == pytest.approx([0.0, 0.05, 0.05])
    assert np.allclose(w.sum(axis=1)[w.abs().sum(axis=1) > 0], 1.0)       # SPY filler


@pytest.mark.parametrize("name,inp", [("cfo_departure", "edgar_cfo_departures"),
                                      ("comment_letter_short", "edgar_comment_letters")])
def test_hedged_short_60_sessions_restart_and_cap(name, inp):
    p = _panel()
    idx = p.close.index
    ev = pd.DataFrame(np.nan, index=idx, columns=p.close.columns)
    ev.iloc[300, 0] = 1.0
    ev.iloc[310, 1] = 1.0
    ev.iloc[310, 2] = 1.0                     # B and C newer than A: A leaves the book
    ev.iloc[330, 0] = 1.0                     # A again: restarts its window, newest
    sig = get_strategy(name)(max_names=2).generate(p, {inp: ev})
    w = sig.targets.ffill().fillna(0.0)
    assert w["A"].iloc[299] == 0 and w["A"].iloc[300] == pytest.approx(-0.05)
    assert w["A"].iloc[310] == 0 and w[["B", "C"]].iloc[310].tolist() == pytest.approx([-0.05, -0.05])
    # at 330: A (0 sessions) first, then B before C (same event session: ticker order)
    assert w[["A", "B", "C"]].iloc[330].tolist() == pytest.approx([-0.05, -0.05, 0.0])
    assert w["A"].iloc[389] == pytest.approx(-0.05) and w["A"].iloc[390] == 0
    assert np.allclose(w.sum(axis=1), 0.0)    # each short hedged with +5% SPY


def test_depart_stem_does_not_match_department_but_retirement_still_counts():
    from data.edgar_text import is_cfo_departure
    assert not is_cfo_departure("Our Chief Financial Officer leads the finance department.")
    assert is_cfo_departure("The Chief Financial Officer will depart the Company on May 1.")
    assert is_cfo_departure("announced his retirement as Chief Financial Officer")
