"""A local simulated broker: MOC orders fill at the close you give it.

Used for dry runs on this machine and for end-to-end tests. State lives in
a JSON file so a simulated account survives between runs.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from trading.core.orders import OrderIntent

from .broker import AccountInfo, BaseBroker, SessionInfo, register_broker
from .calendar import is_session, now_et, previous_session


@register_broker("sim")
class SimBroker(BaseBroker):
    def __init__(self, state_file: str | Path, starting_cash: float = 10_000.0,
                 clock: dt.datetime | None = None, cost_bps: float = 5.0):
        self.path = Path(state_file)
        self.clock = clock
        self.cost_bps = cost_bps
        if self.path.exists():
            self.st = json.loads(self.path.read_text())
        else:
            self.st = {"cash": starting_cash, "positions": {}, "orders": [], "last_prices": {}, "seq": 0}

    # ── persistence ────────────────────────────────────────────────────────
    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.st, indent=1, sort_keys=True))

    # ── BaseBroker ─────────────────────────────────────────────────────────
    def account(self) -> AccountInfo:
        mv = sum(q * self.st["last_prices"].get(s, 0.0) for s, q in self.st["positions"].items())
        eq = self.st["cash"] + mv
        return AccountInfo(equity=eq, cash=self.st["cash"], buying_power=max(self.st["cash"], 0.0))

    def positions(self) -> dict[str, float]:
        return {s: q for s, q in self.st["positions"].items() if q}

    def session(self) -> SessionInfo:
        """US/Eastern clock with NYSE full-day holidays (``clock`` overrides, for tests)."""
        now = self.clock or now_et()
        is_td = is_session(now.date())
        prev = previous_session(now.date())
        close = dt.datetime.combine(now.date(), dt.time(16, 0)) if is_td else None
        return SessionInfo(is_td, now, close, prev)

    def submit_moc(self, orders: list[OrderIntent], tag: str) -> list[dict]:
        out = []
        for o in orders:
            self.st["seq"] += 1
            oid = f"sim-{self.st['seq']}"
            self.st["orders"].append({"id": oid, "symbol": o.symbol, "side": o.side, "qty": o.qty,
                                      "status": "open", "tag": tag})
            out.append({"symbol": o.symbol, "id": oid, "error": None})
        self._save()
        return out

    def open_orders(self, prefix: str | None = None) -> list[dict]:
        return [o for o in self.st["orders"] if o["status"] == "open"
                and (prefix is None or str(o.get("tag", "")).startswith(prefix))]

    def cancel_all(self, prefix: str | None = None) -> int:
        n = 0
        for o in self.open_orders(prefix):
            o["status"] = "cancelled"
            n += 1
        self._save()
        return n

    # ── simulation only ────────────────────────────────────────────────────
    def apply_splits(self, ratios: dict[str, float]) -> None:
        """A real account's share counts change on a split; the simulator's must too."""
        for sym, r in ratios.items():
            if self.st["positions"].get(sym):
                self.st["positions"][sym] *= r
                if sym in self.st["last_prices"]:
                    self.st["last_prices"][sym] /= r
        self._save()

    def settle(self, closes: pd.Series | dict) -> None:
        """Fill every open MOC order at these closes and mark the book."""
        closes = dict(closes)
        for o in self.st["orders"]:
            if o["status"] != "open":
                continue
            px = closes.get(o["symbol"])
            if px is None:
                o["status"] = "rejected"
                continue
            sign = 1 if o["side"] == "buy" else -1
            self.st["positions"][o["symbol"]] = self.st["positions"].get(o["symbol"], 0.0) + sign * o["qty"]
            self.st["cash"] -= sign * o["qty"] * px + abs(o["qty"] * px) * self.cost_bps / 1e4
            o["status"], o["fill_price"] = "filled", px
        self.st["last_prices"].update({k: float(v) for k, v in closes.items()})
        self._save()
