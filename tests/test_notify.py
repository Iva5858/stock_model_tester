"""Slack / Discord notifier: payloads, splitting, daily alert dedupe, digests."""
import datetime as dt

from trading.deploy.notify import (Notifier, chunks, digest, format_post_close,
                                   format_pre_close, webhook_kind)

SLACK = "https://hooks.slack.com/services/T0/B0/xyz"
DISCORD = "https://discord.com/api/webhooks/1/abc"


class Resp:
    def __init__(self, code=204, body=None):
        self.status_code, self._body, self.text = code, body or {}, ""

    def json(self):
        return self._body


def recorder(codes=None):
    sent, codes = [], list(codes or [])

    def post(url, payload):
        sent.append((url, payload))
        return Resp(codes.pop(0) if codes else 204, {"retry_after": 0.01})
    return sent, post


def test_kind_from_url():
    assert webhook_kind(SLACK) == "slack"
    assert webhook_kind(DISCORD) == "discord"
    assert webhook_kind("https://example.org/hook") == "generic"
    assert webhook_kind("") is None and webhook_kind(None) is None


def test_payload_shapes():
    sent, post = recorder()
    Notifier(SLACK, post=post).send("hi")
    Notifier(DISCORD, post=post).send("hi")
    assert sent[0][1] == {"text": "hi"}
    assert sent[1][1]["content"] == "hi"
    assert sent[1][1]["allowed_mentions"] == {"parse": []}


def test_disabled_without_url_sends_nothing():
    sent, post = recorder()
    n = Notifier(None, post=post)
    assert not n.enabled and not n.send("x") and not n.alert("x")
    assert sent == []


def test_chunks_respect_limit_and_keep_text():
    text = "\n".join(f"line {i} " + "x" * 50 for i in range(200))
    parts = chunks(text, 1900)
    assert len(parts) > 1 and all(len(p) <= 1900 for p in parts)
    assert "\n".join(parts) == text
    assert all(len(p) <= 100 for p in chunks("y" * 450, 100))


def test_discord_long_message_is_split():
    sent, post = recorder()
    Notifier(DISCORD, post=post).send("\n".join("z" * 80 for _ in range(60)))
    assert len(sent) >= 3 and all(len(p["content"]) <= 2000 for _, p in sent)


def test_alert_dedupes_within_a_day(tmp_path):
    sent, post = recorder()
    n = Notifier(SLACK, state_file=tmp_path / "n.json", post=post)
    d = dt.date(2026, 12, 16)
    assert n.alert("pre-close aborted", d)
    assert not n.alert("pre-close aborted", d)             # same day, same text
    assert n.alert("other problem", d)
    assert n.alert("pre-close aborted", d + dt.timedelta(days=1))
    assert len(sent) == 3


def test_failed_alert_is_retried_next_run(tmp_path):
    sent, post = recorder([500])
    n = Notifier(SLACK, state_file=tmp_path / "n.json", post=post)
    assert not n.alert("x", dt.date(2026, 12, 16))
    assert n.alert("x", dt.date(2026, 12, 16))


def test_rate_limit_retried_once():
    sent, post = recorder([429, 204])
    assert Notifier(DISCORD, post=post).send("hi")
    assert len(sent) == 2


def test_send_never_raises():
    def boom(url, payload):
        raise ConnectionError("offline")
    assert Notifier(SLACK, post=boom).send("hi") is False


def test_formatters_and_digest(tmp_path):
    pre = {"status": "submitted", "capital": 50000, "rebalance": True, "live_money": False,
           "orders": [{"symbol": "AAA", "side": "buy", "qty": 10, "notional": 1500.0},
                      {"symbol": "BBB", "side": "sell", "qty": 5, "notional": 500.0}],
           "results": [{"symbol": "AAA", "id": "1", "error": None}],
           "target": {"AAA": 0.3, "SPY": 0.5}}
    msg = format_pre_close("acct", pre)
    assert "2 MOC orders" in msg and "1 buy / 1 sell" in msg and "SPY 50%" in msg and "paper" in msg
    assert format_pre_close("acct", {"status": "skipped"}) is None

    post = {"status": "done", "equity": 50500.0, "risk_action": {"exit": ["AAA"], "liquidate": False}}
    m2 = format_post_close("acct", post, 50000.0)
    assert "+$500" in m2 and "+1.00%" in m2 and "AAA" in m2
    assert "day" not in format_post_close("acct", post, None)

    n = Notifier(SLACK, state_file=tmp_path / "n.json")
    n.remember_equity("acct", 123.0)
    assert n.last_equity("acct") == 123.0

    assert digest("post-close", [None, None]) is None
    assert digest("post-close", [m2], dt.date(2026, 12, 16)).startswith("📊 After the close · 2026-12-16")
