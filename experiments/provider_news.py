"""Signal provider for the news strategies (``news_regime``, ``news_movers``).

- ``news_brief``: every research brief saved in ``data/research/briefs/``
  (written live by the research agent), as a frame indexed by the time each
  brief was written. Only briefs that exist on disk are used: there is no
  historical backfill, because an LLM asked about the past already knows
  what happened next.
"""
from __future__ import annotations

from data.news_briefs import BRIEF_DIR, briefs_frame, load_briefs
from experiments.providers import register_signal_provider


@register_signal_provider("news_brief")
def news_brief(panel, execution_lag: int = 1, **kw):
    briefs = load_briefs(kw.get("root", BRIEF_DIR))
    frame = briefs_frame(briefs)
    return frame, {"n_briefs": len(frame),
                   "first": str(frame.index[0]) if len(frame) else None,
                   "last": str(frame.index[-1]) if len(frame) else None}
