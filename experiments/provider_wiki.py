"""Signal provider ``wiki_attention``: abnormal Wikipedia attention (v10 trial 217).

Data: English Wikipedia daily user pageviews of each ticker's article
(``data/wiki_attention.py``: Wikidata ticker mapping, today's titles,
Wikimedia REST API from 2015-07-01).

Score at session *t* (pre-registered, ``docs/research/PREREGISTRATION_v10.md``
section D): a = ln(mean daily views over the last 21 days) − ln(mean daily
views over the 126 days before those), using pageview days through *t* − 1
(views of UTC day *d* are usable from session *d+1*). The 126-day window
needs at least 100 days with data. "Days" are calendar days of the daily
pageview series; a day the API omits (no views recorded) is a day without
data and is left out of the means (see Deviations 217).

Evidence: Moat et al. (2013, Sci. Rep.); Behrendt, Peter & Zimmermann (2020);
Pyun (2025, SSRN).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import wiki_attention

from .providers import register_signal_provider

SHORT_WINDOW = 21
LONG_WINDOW = 126
MIN_LONG_DAYS = 100


# ── pure helpers (unit-tested offline) ───────────────────────────────────────

def views_frame(rows: pd.DataFrame, end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Long article/date/views rows -> calendar day x article (NaN = no data that day).

    The index runs every calendar day from the first row to ``end`` (default:
    the last row), so rolling windows count days, not rows.
    """
    if rows.empty:
        return pd.DataFrame(dtype=float)
    wide = rows.pivot_table(index="date", columns="article", values="views", aggfunc="sum").astype(float)
    last = pd.Timestamp(end) if end is not None else wide.index.max()
    return wide.reindex(pd.date_range(wide.index.min(), last, freq="D"))


def attention_score(views: pd.DataFrame, short: int = SHORT_WINDOW, long: int = LONG_WINDOW,
                    min_long: int = MIN_LONG_DAYS) -> pd.DataFrame:
    """Per day *d*: ln(mean of days with data in [d−short+1, d]) − ln(mean of
    days with data in the ``long`` days before that); NaN unless the long
    window has at least ``min_long`` days with data (and the short one ≥ 1)."""
    s = views.rolling(short, min_periods=1).mean()
    lg = views.shift(short).rolling(long, min_periods=min_long).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.log(s.where(s > 0)) - np.log(lg.where(lg > 0))
    return a


def to_sessions(score: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Value at session *t* = the score of calendar day *t* − 1 (data through *t* − 1).

    Sessions whose previous day is outside the score's days (before the
    data or after the cache's last fetched day) get NaN.
    """
    prev = pd.DatetimeIndex(index).normalize() - pd.Timedelta(days=1)
    out = score.reindex(prev)
    out.index = index
    return out


def ticker_scores(article_score: pd.DataFrame, mapping: pd.DataFrame, columns) -> pd.DataFrame:
    """Session x article -> session x ticker via the mapping (shared articles copied)."""
    cols = list(columns)
    out = pd.DataFrame(np.nan, index=article_score.index, columns=cols)
    for t, a in zip(mapping["ticker"], mapping["article"]):
        if t in out.columns and a in article_score.columns:
            out[t] = article_score[a].to_numpy()
    return out


# ── provider ─────────────────────────────────────────────────────────────────

@register_signal_provider("wiki_attention")
def wiki_attention_provider(panel, execution_lag: int = 1, refresh: bool = False,
                            rows: pd.DataFrame | None = None, mapping: pd.DataFrame | None = None,
                            **kwargs):
    """date x ticker attention score ``a``, point in time (see module doc).

    ``execution_lag`` is applied by the engine; the d+1 pageview lag here is
    separate and always on. ``rows``/``mapping`` can be passed to skip the
    cache (tests). The mapping and pageviews are built (resumably) when
    ``refresh`` is set or the cache is empty.
    """
    index, columns = panel.close.index, panel.close.columns
    if mapping is None:
        mapping = wiki_attention.load_mapping()
        if refresh or mapping.empty:
            mapping = wiki_attention.build_mapping(
                tickers=[c for c in columns if c != "SPY"], refresh=refresh)
    if rows is None:
        rows = wiki_attention.load_pageviews()
        if refresh or rows.empty:
            rows = wiki_attention.download(sorted(set(mapping["article"].dropna())))
    mapping = mapping[mapping["ticker"].isin(set(columns))]
    rows = rows[rows["article"].isin(set(mapping["article"]))]
    views = views_frame(rows)
    score = to_sessions(attention_score(views), index) if len(views) else \
        pd.DataFrame(index=index, dtype=float)
    signal = ticker_scores(score, mapping, columns)

    member = panel.membership.reindex(index=index, columns=columns).fillna(False).astype(bool)
    if "SPY" in member.columns:
        member["SPY"] = False
    n_members = member.sum(axis=1)
    mapped = member[[c for c in columns if c in set(mapping["ticker"])]].sum(axis=1)
    covered = (signal.notna() & member).sum(axis=1)
    share = covered / n_members.where(n_members > 0)
    since = index >= wiki_attention.FIRST_DAY
    year = index.year
    diag = {
        "mapped_tickers": float(len(mapping)),
        "articles_with_views": float(rows["article"].nunique()) if len(rows) else 0.0,
        "first_view_day": str(views.index.min().date()) if len(views) else "",
        "last_view_day": str(views.index.max().date()) if len(views) else "",
        "mapped_share_of_member_days_since_2015_07": float(mapped[since].sum() / n_members[since].sum())
        if since.any() and n_members[since].sum() > 0 else 0.0,
        "coverage_of_members_by_year": share.groupby(year).mean(),
        "names_with_signal_by_year": covered.groupby(year).mean(),
    }
    return signal, diag
