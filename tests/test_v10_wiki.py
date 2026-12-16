"""v10 trial 217 ``wiki_attention``: mapping, API parsing, score math and timing (offline)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from data import wiki_attention as wa  # noqa: E402
from experiments.provider_wiki import (attention_score, ticker_scores, to_sessions,  # noqa: E402
                                       views_frame)
from experiments.providers import get_signal_provider  # noqa: E402
from strategy.library import get_strategy  # noqa: E402
from tests.test_strategies import make_panel  # noqa: E402


# ── API response parsing ─────────────────────────────────────────────────────

SPARQL = {"results": {"bindings": [
    {"item": {"value": "http://www.wikidata.org/entity/Q312"},
     "ticker": {"value": "AAPL"}, "exch": {"value": "http://www.wikidata.org/entity/Q82059"},
     "article": {"value": "https://en.wikipedia.org/wiki/Apple_Inc."}},
    {"item": {"value": "http://www.wikidata.org/entity/Q217583"},
     "ticker": {"value": "BRK.B"}, "exch": {"value": "http://www.wikidata.org/entity/Q13677"},
     "article": {"value": "https://en.wikipedia.org/wiki/Berkshire_Hathaway"},
     "end": {"value": "2030-01-01T00:00:00Z"}},
    {"item": {"value": "http://www.wikidata.org/entity/Q35476"},
     "ticker": {"value": "T"}, "exch": {"value": "http://www.wikidata.org/entity/Q13677"},
     "article": {"value": "https://en.wikipedia.org/wiki/AT%26T"}},
    {"item": {"value": "http://www.wikidata.org/entity/Q1"}, "ticker": {"value": "X"}},  # no article
]}}

PAGEVIEWS = {"items": [
    {"project": "en.wikipedia", "article": "Apple_Inc.", "granularity": "daily",
     "timestamp": "2024010100", "access": "all-access", "agent": "user", "views": 1200},
    {"project": "en.wikipedia", "article": "Apple_Inc.", "granularity": "daily",
     "timestamp": "2024010300", "access": "all-access", "agent": "user", "views": 800},
]}


def test_parse_sparql():
    df = wa.parse_sparql(SPARQL, "wikidata_qualifier")
    assert list(df["ticker"]) == ["AAPL", "BRK-B", "T"]
    assert list(df["article"]) == ["Apple Inc.", "Berkshire Hathaway", "AT&T"]
    assert list(df["exchange"]) == ["Nasdaq", "NYSE", "NYSE"]
    assert df.loc[1, "end"] == "2030-01-01T00:00:00Z" and pd.isna(df.loc[0, "end"])
    assert wa.parse_sparql({}, "x").empty


def test_parse_pageviews_keeps_gaps():
    df = wa.parse_pageviews(PAGEVIEWS)
    assert list(df["date"]) == [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-03")]
    assert list(df["views"]) == [1200, 800]
    assert wa.parse_pageviews({}).empty


def test_parse_search_and_company_check():
    payload = {"query": {"pages": {"5": {"title": "Fifth Third Bank", "index": 1,
                                         "pageprops": {"wikibase_item": "Q1415389"}}}}}
    assert wa.parse_search(payload) == ("Fifth Third Bank", "Q1415389")
    assert wa.parse_search({"query": {}}) is None
    company = {"claims": {"P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q891723"}}}}]}}
    listed = {"claims": {"P414": [{}]}}
    person = {"claims": {"P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q5"}}}}]}}
    assert wa.is_company_entity(company) and wa.is_company_entity(listed)
    assert not wa.is_company_entity(person) and not wa.is_company_entity({})


def test_accept_search_hit_is_strict():
    company = {"claims": {"P414": [{}]}}
    assert wa.accept_search_hit("PayPal", ["PayPal", "PAYPAL HOLDINGS, INC."], company) == (1.0, "PayPal")
    assert wa.accept_search_hit("PayPal", ["PayPal"], {}) is None                  # not a company
    assert wa.accept_search_hit("FedEx", ["FedEx Freight"], company) is None       # parent, not the spin-off
    assert wa.accept_search_hit("Federal Home Loan Banks", ["FEDERAL HOME LOAN MORTGAGE CORP"],
                                company) is None


def test_parse_redirects_follows_chain():
    payload = {"query": {"normalized": [{"from": "apple_Inc.", "to": "Apple_Inc."}],
                         "redirects": [{"from": "Facebook, Inc.", "to": "Meta Platforms"},
                                       {"from": "Old", "to": "Mid"}, {"from": "Mid", "to": "New"}]}}
    r = wa.parse_redirects(payload)
    assert r["Facebook, Inc."] == "Meta Platforms"
    assert r["Old"] == "New"


def test_pageviews_url_encodes_title():
    url = wa.pageviews_url("AT&T", pd.Timestamp("2015-07-01"), pd.Timestamp("2015-07-31"))
    assert "/user/AT%26T/daily/20150701/20150731" in url
    assert "AC%2FDC" in wa.pageviews_url("AC/DC", pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-02"))
    assert "Apple_Inc." in wa.pageviews_url("Apple Inc.", pd.Timestamp("2020-01-01"),
                                            pd.Timestamp("2020-01-02"))


# ── mapping sanity filter ────────────────────────────────────────────────────

def test_name_similarity():
    assert wa.name_similarity("AT&T Inc.", "AT&T") == 1.0
    assert wa.name_similarity("Alphabet Inc. (Class A)", "Alphabet Inc.") == 1.0
    assert wa.name_similarity("EXXON MOBIL CORP", "ExxonMobil") == 1.0
    assert wa.name_similarity("Dow Inc.", "Dow Chemical Company") == 0.8
    assert wa.name_similarity("Citigroup", "Chrysler") == 0.0
    assert wa.name_similarity("AMD", "Advanced Micro Devices") == 0.6       # acronym
    assert wa.name_similarity("O'Reilly Auto Parts", "O'Reilly Automotive") < wa.MIN_SIMILARITY
    assert wa.raw_overlap("American Airlines Group", "American Airlines Group Inc.") > \
        wa.raw_overlap("American Airlines", "American Airlines Group Inc.")


def test_candidate_similarity_priority_and_ticker_title():
    names = ["HP Inc.", "HEWLETT PACKARD CO"]
    assert wa.candidate_similarity("HP Inc.", "HPQ", names)[0] > \
        wa.candidate_similarity("Hewlett-Packard", "HPQ", names)[0]
    assert wa.candidate_similarity("FICO", "FICO", ["Fair Isaac"])[0] == 0.6


def _cands(rows):
    return pd.DataFrame([dict(item="Q", exchange="NYSE", start=None, end=None,
                              source="wikidata_qualifier", **r) for r in rows])


def test_choose_articles_picks_name_match_and_drops_doubtful():
    cands = _cands([
        {"ticker": "C", "article": "Chrysler"}, {"ticker": "C", "article": "Citigroup"},
        {"ticker": "DOW", "article": "Dow Chemical Company"}, {"ticker": "DOW", "article": "Dow Inc."},
        {"ticker": "RE", "article": "Reused Ticker Corp"},                 # wrong company: dropped
        {"ticker": "NONAME", "article": "Something"},                      # no reference name
        {"ticker": "TIE", "article": "Acme Widgets"}, {"ticker": "TIE", "article": "Acme Gadgets"},
        {"ticker": "AAL", "article": "American Airlines"},
        {"ticker": "AAL", "article": "American Airlines Group"},
        {"ticker": "HPQ", "article": "Hewlett-Packard"}, {"ticker": "HPQ", "article": "HP Inc."},
    ])
    names = {"C": ["Citigroup"], "DOW": ["Dow Inc."], "RE": ["Everest Group"],
             "TIE": ["Acme"], "AAL": ["American Airlines Group Inc.", "AMERICAN AIRLINES INC"],
             "HPQ": ["HP Inc.", "HEWLETT PACKARD CO"]}
    m = wa.choose_articles(cands, names).set_index("ticker")["article"]
    assert m["C"] == "Citigroup"
    assert m["DOW"] == "Dow Inc."
    assert "RE" not in m and "NONAME" not in m
    assert "TIE" not in m                                  # unbreakable tie -> dropped, not guessed
    assert m["AAL"] == "American Airlines Group"           # raw-word tie-break
    assert m["HPQ"] == "HP Inc."                           # primary (snapshot) name wins


def test_choose_articles_prefers_current_listing_on_tie():
    cands = _cands([{"ticker": "GOOGL", "article": "Alphabet Inc."}])
    old = _cands([{"ticker": "GOOGL", "article": "Alphabet Inc"}])
    old["end"] = "2015-10-02T00:00:00Z"
    m = wa.choose_articles(pd.concat([old, cands], ignore_index=True), {"GOOGL": ["Alphabet Inc."]})
    assert m.loc[0, "article"] == "Alphabet Inc."


# ── score math, windows, min-days rule, timing ───────────────────────────────

def _rows(article, start, values):
    d = pd.date_range(start, periods=len(values), freq="D")
    return pd.DataFrame({"article": article, "date": d, "views": values})


def test_attention_score_math_and_windows():
    vals = np.r_[np.full(126, 100.0), np.full(21, 400.0)]
    views = views_frame(_rows("A", "2020-01-01", vals))
    a = attention_score(views)["A"]
    last = views.index[-1]
    assert a[last] == pytest.approx(np.log(400) - np.log(100))
    # first valid day: 21 + 100 days of history
    assert a.first_valid_index() == views.index[21 + 100 - 1]
    # mixed: 21-day window mean, then the 126 days before it
    rng = np.random.default_rng(0)
    x = rng.uniform(10, 1000, 300)
    v2 = views_frame(_rows("B", "2020-01-01", x))
    b = attention_score(v2)["B"]
    i = 250
    exp = np.log(x[i - 20:i + 1].mean()) - np.log(x[i - 146:i - 20].mean())
    assert b.iloc[i] == pytest.approx(exp)


def test_min_days_rule_and_missing_days_excluded():
    vals = np.r_[np.full(126, 50.0), np.full(21, 50.0)]
    rows = _rows("A", "2020-01-01", vals)
    # drop 27 days in the long window: 99 days with data -> no score
    gap = rows.iloc[:126].sample(27, random_state=1).index
    v = views_frame(rows.drop(gap))
    assert np.isnan(attention_score(v)["A"].iloc[-1])
    # drop 26: 100 days with data -> score; missing days do not count as zero
    gap = rows.iloc[:126].sample(26, random_state=1).index
    v = views_frame(rows.drop(gap))
    assert attention_score(v)["A"].iloc[-1] == pytest.approx(0.0)


def test_to_sessions_uses_previous_calendar_day():
    days = pd.date_range("2024-01-01", "2024-01-31", freq="D")
    score = pd.DataFrame({"A": np.arange(len(days), dtype=float)}, index=days)
    sess = pd.DatetimeIndex(["2024-01-02", "2024-01-08", "2024-02-02"])  # Tue, Mon, after data
    out = to_sessions(score, sess)["A"]
    assert out.iloc[0] == score.loc["2024-01-01", "A"]
    assert out.iloc[1] == score.loc["2024-01-07", "A"]          # Monday sees Sunday's views
    assert np.isnan(out.iloc[2])                                 # 2024-02-01 not fetched yet


def test_ticker_scores_shares_articles():
    idx = pd.bdate_range("2024-01-01", periods=3)
    s = pd.DataFrame({"Alphabet Inc.": [1.0, 2.0, 3.0]}, index=idx)
    m = pd.DataFrame({"ticker": ["GOOG", "GOOGL", "ZZZ"], "article": ["Alphabet Inc."] * 2 + ["None"]})
    out = ticker_scores(s, m, ["GOOG", "GOOGL", "ZZZ", "SPY"])
    assert list(out["GOOG"]) == [1.0, 2.0, 3.0] == list(out["GOOGL"])
    assert out["ZZZ"].isna().all() and out["SPY"].isna().all()


def test_provider_end_to_end_no_lookahead():
    panel = make_panel(n_days=400)
    cols = [c for c in panel.close.columns if c != "SPY"]
    rng = np.random.default_rng(3)
    days = pd.date_range(panel.close.index[0] - pd.Timedelta(days=200), panel.close.index[-1], freq="D")
    rows = pd.concat([pd.DataFrame({"article": f"Art {c}", "date": days,
                                    "views": rng.integers(1, 5000, len(days))}) for c in cols])
    mapping = pd.DataFrame({"ticker": cols, "article": [f"Art {c}" for c in cols]})
    prov = get_signal_provider("wiki_attention")
    sig, diag = prov(panel, rows=rows, mapping=mapping)
    assert sig.shape == panel.close.shape and sig["SPY"].isna().all()
    assert diag["mapped_tickers"] == len(cols)
    # changing views on day d changes the score from session d+1 on, never at d
    t = panel.close.index[300]
    bumped = rows.copy()
    bumped.loc[(bumped["date"] == t) & (bumped["article"] == f"Art {cols[0]}"), "views"] = 10**7
    sig2, _ = prov(panel, rows=bumped, mapping=mapping)
    assert sig2.loc[:t, cols[0]].equals(sig.loc[:t, cols[0]])
    nxt = panel.close.index[301]
    assert sig2.loc[nxt, cols[0]] > sig.loc[nxt, cols[0]]


def test_strategy_top_decile_monthly():
    panel = make_panel(n_days=400)
    strat = get_strategy("wiki_attention")()
    sig = strat.generate(panel, strat.example_inputs(panel))
    rows = sig.targets.dropna(how="all")
    assert len(rows) > 0 and (rows.index.day <= 7).all()
    held = (rows > 0).sum(axis=1)
    assert held.max() <= 6 and (rows.sum(axis=1).round(9).isin([0.0, 1.0])).all()
    with pytest.raises(ValueError):
        strat.generate(panel, {})
