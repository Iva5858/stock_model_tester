"""News-research pipeline: brief validation, the fixed rule, timing, agent plumbing."""
import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from data.news_briefs import briefs_frame, load_briefs, normalise, save_brief
from strategy.library.news_regime import NewsRegime, brief_to_weights, quant_view

P = NewsRegime.defaults


def raw_brief(risk=0.6, conf=0.8, stand_down=False, stocks=(), sectors=None):
    return {"market": {"risk_score": risk, "confidence": conf, "stand_down": stand_down,
                       "stand_down_reason": "", "summary": "s"},
            "sectors": [{"etf": k, "score": v, "reason": ""} for k, v in (sectors or {}).items()],
            "stocks": [{"ticker": t, "score": s, "confidence": c, "horizon": "daily", "catalyst": ""}
                       for t, s, c in stocks],
            "watchlist": [], "events": [], "report_markdown": "# r", "sources": []}


def brief(**kw):
    return normalise(raw_brief(**kw), date="2026-12-17", kind="morning",
                     generated_at="2026-12-17T06:05:00", model="m")


# ── validation ─────────────────────────────────────────────────────────────
def test_normalise_clips_and_drops_bad_values():
    r = raw_brief(risk=7, conf=-2, stocks=[("aapl", 3, 2), ("bad ticker!", 1, 1), ("AAPL", 1, 1),
                                           ("SPY", 1, 1), ("XLK", 1, 1), ("BRK.B", 0.5, "x")],
                  sectors={"XLK": 2, "ZZZ": 1})
    b = normalise(r, date="d", kind="midday", generated_at="2026-12-17T14:30:00", model="m")
    assert b["market"]["risk_score"] == 1 and b["market"]["confidence"] == 0
    assert [s["ticker"] for s in b["stocks"]] == ["AAPL", "BRK-B"]      # dupes, SPY, ETFs, junk dropped
    assert b["stocks"][0]["score"] == 1 and b["stocks"][1]["confidence"] == 0
    assert set(b["sectors"]) == {"XLK"} and b["sectors"]["XLK"]["score"] == 1
    with pytest.raises(ValueError):
        normalise(r, date="d", kind="evening", generated_at="x", model="m")


def test_save_and_load_roundtrip(tmp_path):
    b = brief()
    save_brief(b, "# report", root=tmp_path / "b", report_root=tmp_path / "r")
    assert (tmp_path / "r" / "2026-12-17_morning.md").read_text() == "# report"
    loaded = load_briefs(tmp_path / "b")
    assert loaded == [b]
    f = briefs_frame(loaded)
    assert f.index[0] == pd.Timestamp("2026-12-17 06:05")


# ── the rule ───────────────────────────────────────────────────────────────
def test_rule_exposure_sleeves_and_caps():
    b = brief(risk=0.6, conf=0.8, stocks=[("AAA", 0.9, 0.9), ("BBB", 0.5, 0.9), ("CCC", 0.3, 0.9),
                                          ("DDD", -0.9, 0.9), ("ZZZ", 1, 1)],
              sectors={"XLK": 0.8, "XLE": 0.5, "XLU": 0.2, "XLV": 0.4, "XLF": 0.35})
    w = brief_to_weights(b, {"AAA", "BBB", "CCC", "DDD"}, {"XLK", "XLE", "XLU", "XLV", "XLF"}, P)
    E = 0.5 + 0.5 * 0.6 * 0.8                                          # no price history: agent only
    assert w.sum() == pytest.approx(E)
    assert set(w.index) == {"AAA", "BBB", "CCC", "XLK", "XLE", "XLV", "SPY"}   # DDD negative, ZZZ not tradable
    assert w["AAA"] == pytest.approx(0.4 * E / 10)                    # one slot of ten, never the whole sleeve
    assert w["XLK"] == pytest.approx(0.3 * E / 3)
    assert (w >= 0).all()


def test_rule_stand_down_and_risk_off():
    assert brief_to_weights(brief(stand_down=True), set(), set(), P).empty
    w = brief_to_weights(brief(risk=-1, conf=1), set(), set(), P)
    assert w.sum() == 0 or w.empty                                    # E = 0: all cash
    w = brief_to_weights(brief(risk=0, conf=0), set(), set(), P)
    assert w.to_dict() == {"SPY": 0.5}                                # neutral = half invested


def _panel(n=40):
    idx = pd.bdate_range("2026-11-02", periods=n)
    cols = ["SPY", "AAA", "BBB", "XLK"]
    close = pd.DataFrame(100.0, index=idx, columns=cols)
    mem = pd.DataFrame(False, index=idx, columns=cols)
    mem[["AAA", "BBB"]] = True

    class P_:
        pass
    p = P_()
    p.close, p.open, p.volume, p.membership = close, close, close * 0 + 1e6, mem
    p.sectors = {"SPY": "Index", "AAA": "Tech", "BBB": "Tech", "XLK": "Information Technology"}
    p.rf_daily = None
    return p


def test_generate_maps_brief_to_previous_session():
    p = _panel()
    day = p.close.index[10]
    frame = briefs_frame([{**brief(stocks=[("AAA", 1, 1)]), "generated_at": f"{day.date()}T06:05:00"}])
    sig = NewsRegime().generate(p, {"news_brief": frame})
    rows = sig.targets.dropna(how="all")
    assert list(rows.index) == [p.close.index[9]]                     # decided before day's open, lag 1 -> traded at day's close
    agent_E, quant_E = 0.5 + 0.5 * 0.6 * 0.8, 1.0                      # flat prices: trend up, no vol
    assert rows.iloc[0]["AAA"] > 0 and rows.iloc[0].sum() == pytest.approx(0.5 * agent_E + 0.5 * quant_E)
    empty = NewsRegime().generate(p, {"news_brief": briefs_frame([])})
    assert empty.targets.isna().all().all()                           # no briefs, no trades


def test_live_snapshot_latest_brief_and_staleness():
    p = _panel()
    morning = {**brief(stocks=[("AAA", 1, 1)]), "generated_at": "2026-12-17T06:05:00"}
    midday = {**brief(risk=-0.5, conf=1.0), "generated_at": "2026-12-17T14:30:00"}
    f = briefs_frame([morning, midday])
    s = NewsRegime()
    w, at = s.live_snapshot(p, {"news_brief": f}, pd.Timestamp("2026-12-17 09:10"))
    assert at == pd.Timestamp("2026-12-17 06:05") and w["AAA"] > 0   # the afternoon brief is not visible yet
    w, at = s.live_snapshot(p, {"news_brief": f}, pd.Timestamp("2026-12-17 15:05"))
    assert at == pd.Timestamp("2026-12-17 14:30") and w.sum() == pytest.approx(0.5 * 0.25 + 0.5 * 1.0)
    w, at = s.live_snapshot(p, {"news_brief": f}, pd.Timestamp("2026-12-22 09:10"))
    assert w.sum() == 0 and at == pd.Timestamp("2026-12-22")          # stale: cash, decided once today
    w, at = s.live_snapshot(p, {"news_brief": briefs_frame([])}, pd.Timestamp("2026-12-17 09:10"))
    assert w.sum() == 0


# ── agent plumbing (no network: the Claude call is faked) ─────────────────
def test_research_run_saves_brief_watchlist_and_merges(tmp_path, monkeypatch):
    import data.news_briefs as nb
    import trading.deploy.research_agent as ra
    monkeypatch.setattr(nb, "BRIEF_DIR", tmp_path / "b")
    monkeypatch.setattr(ra, "load_briefs", lambda: nb.load_briefs(tmp_path / "b"))
    monkeypatch.setattr(ra, "save_brief", lambda b, report_md="": nb.save_brief(
        b, report_md, root=tmp_path / "b", report_root=tmp_path / "r"))
    monkeypatch.setattr(ra, "load_watchlist", lambda: nb.load_watchlist(tmp_path / "w.json"))
    monkeypatch.setattr(ra, "save_watchlist", lambda items: nb.save_watchlist(items, tmp_path / "w.json"))
    prompts = []

    def fake(prompt, model):
        prompts.append(prompt)
        r = raw_brief(stocks=[("AAA", 0.9, 0.9)])
        r["watchlist"] = [{"id": "fed-cuts", "theme": "Fed cutting path", "horizon": "monthly",
                           "status": "new", "first_seen": "2026-12-17", "update": "x", "affects": ["XLF"]}]
        return r, {"web_searches": 12, "duration_s": 300}

    b = ra.run_research("morning", dt.datetime(2026, 12, 17, 6, 0), notify=False, caller=fake, account=None,
                        movers_fn=lambda k, n: [{"ticker": "AAA", "move": -0.07, "sigma": 0.02, "z": -3.5}])
    assert b["stocks"][0]["ticker"] == "AAA" and b["run"]["web_searches"] == 12
    assert (tmp_path / "b" / "2026-12-17_morning.json").exists()
    assert (tmp_path / "r" / "2026-12-17_morning.md").exists()
    w = json.loads((tmp_path / "w.json").read_text())
    assert w[0]["id"] == "fed-cuts" and w[0]["status_since"] == "2026-12-17"

    def fake2(prompt, model):                                         # forgets the theme the next day
        prompts.append(prompt)
        return raw_brief(), {}
    ra.run_research("morning", dt.datetime(2026, 12, 18, 6, 0), notify=False, caller=fake2, account=None,
                    movers_fn=None)
    assert "fed-cuts" in prompts[-1]                                  # the agent is shown its old watchlist
    w = json.loads((tmp_path / "w.json").read_text())
    assert [x["id"] for x in w] == ["fed-cuts"]                       # kept, not silently dropped


def test_watchlist_prunes_old_resolved_items():
    from trading.deploy.research_agent import merge_watchlist
    old = [{"id": "a", "theme": "A", "horizon": "daily", "status": "resolved", "first_seen": "2026-10-01",
            "status_since": "2026-10-20", "update": "", "affects": []},
           {"id": "b", "theme": "B", "horizon": "yearly", "status": "ongoing", "first_seen": "2026-01-01",
            "status_since": "2026-01-01", "update": "", "affects": []}]
    out = merge_watchlist(old, [], dt.date(2026, 12, 17))
    assert [w["id"] for w in out] == ["b"]


def test_due_kind_windows(tmp_path, monkeypatch):
    import trading.deploy.research_agent as ra
    monkeypatch.setattr(ra, "_is_session", lambda d: d.weekday() < 5)
    assert ra.due_kind(dt.datetime(2026, 12, 17, 6, 0), tmp_path) == "morning"
    assert ra.due_kind(dt.datetime(2026, 12, 17, 9, 30), tmp_path) is None
    assert ra.due_kind(dt.datetime(2026, 12, 17, 14, 0), tmp_path) == "midday"
    assert ra.due_kind(dt.datetime(2026, 12, 19, 6, 0), tmp_path) is None      # Saturday
    (tmp_path / "2026-12-17_morning.json").write_text("{}")
    assert ra.due_kind(dt.datetime(2026, 12, 17, 6, 30), tmp_path) is None     # already written


def test_prompt_contains_rules_and_schema_fields():
    from trading.deploy.research_agent import build_prompt
    p = build_prompt("midday", dt.datetime(2026, 12, 17, 14, 0), [], [], ["AAA"])
    for s in ("MIDDAY", "stand_down", "watchlist", "AAA", "XLRE", "Never invent", "Geopolitics",
              "tariffs", "Congress", "central banks", "transmission"):
        assert s in p


# ── the quant check: news alone is not enough ─────────────────────────────
def _trend_panel():
    idx = pd.bdate_range("2025-06-02", periods=300)
    t = np.arange(300)
    rng = np.random.default_rng(0)
    cols = {"SPY": 100 * 1.0004 ** t, "UP": 50 * 1.001 ** t, "UP2": 30 * 1.0008 ** t,
            "DOWN": 80 * 0.998 ** t, "WILD": 40 * np.exp(np.cumsum(rng.normal(0, 0.04, 300))),
            "XLK": 60 * 1.001 ** t, "XLE": 60 * 0.999 ** t}
    close = pd.DataFrame(cols, index=idx)
    mem = pd.DataFrame(False, index=idx, columns=close.columns)
    mem[["UP", "UP2", "DOWN", "WILD"]] = True

    class P_:
        pass
    p = P_()
    p.close, p.open, p.volume, p.membership = close, close, close * 0 + 1e6, mem
    p.sectors = {"SPY": "Index", "UP": "Tech", "UP2": "Tech", "DOWN": "Tech", "WILD": "Tech",
                 "XLK": "Information Technology", "XLE": "Energy"}
    p.rf_daily = None
    return p


def test_quant_check_vetoes_good_news_on_weak_stocks():
    p = _trend_panel()
    row = p.close.index[-1]
    q = quant_view(p, row)
    assert not q["above_sma"]["DOWN"] and q["above_sma"]["UP"]
    b = brief(risk=0.5, conf=0.8, stocks=[("DOWN", 1, 1), ("WILD", 1, 1), ("UP", 0.5, 0.6)],
              sectors={"XLK": 0.5, "XLE": 0.9})
    w = brief_to_weights(b, {"UP", "UP2", "DOWN", "WILD"}, {"XLK", "XLE"}, NewsRegime.defaults, q)
    assert "DOWN" not in w and "XLE" not in w       # great news, but downtrend: vetoed
    assert "UP" in w and "XLK" in w                  # news and numbers agree
    assert "UP2" not in w                            # strong numbers but no news: not bought
    assert w.sum() == pytest.approx(0.5 * (0.5 + 0.5 * 0.4) + 0.5 * q["quant_E"])


def test_quant_view_uses_data_up_to_row_only():
    p = _trend_panel()
    row = p.close.index[-50]
    a = quant_view(p, row)

    class Cut:
        pass
    c = Cut()
    c.close, c.membership, c.sectors = p.close.loc[:row], p.membership.loc[:row], p.sectors
    b = quant_view(c, row)
    pd.testing.assert_series_equal(a["stock_score"], b["stock_score"])
    assert a["quant_E"] == b["quant_E"]
