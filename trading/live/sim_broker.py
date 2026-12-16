"""A local simulated broker: MOC orders fill at the close, MOO orders at the open you give it.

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
        opn = dt.datetime.combine(now.date(), dt.time(9, 30)) if is_td else None
        return SessionInfo(is_td, now, close, prev, opn)

    def submit(self, orders: list[OrderIntent], tag: str, tif: str = "cls") -> list[dict]:
        if tif not in ("cls", "opg"):
            raise ValueError(f"unsupported time in force {tif!r}")
        out = []
        for o in orders:
            self.st["seq"] += 1
            oid = f"sim-{self.st['seq']}"
            self.st["orders"].append({"id": oid, "symbol": o.symbol, "side": o.side, "qty": o.qty,
                                      "status": "open", "tag": tag, "tif": tif})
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

    def _fill(self, tif: str, prices: dict) -> list[str]:
        rejected = []
        for o in self.st["orders"]:
            if o["status"] != "open" or o.get("tif", "cls") != tif:
                continue
            px = prices.get(o["symbol"])
            if px is None or not px > 0:
                o["status"] = "rejected"
                rejected.append(o["symbol"])
                continue
            sign = 1 if o["side"] == "buy" else -1
            self.st["positions"][o["symbol"]] = self.st["positions"].get(o["symbol"], 0.0) + sign * o["qty"]
            self.st["cash"] -= sign * o["qty"] * px + abs(o["qty"] * px) * self.cost_bps / 1e4
            o["status"], o["fill_price"] = "filled", px
        return rejected

    def has_open(self, tif: str, prefix: str | None = None) -> bool:
        return any(o.get("tif", "cls") == tif for o in self.open_orders(prefix))

    def settle_open(self, opens: pd.Series | dict) -> list[str]:
        """Fill every open market-on-open order at these opens and mark the book.
        Returns the symbols rejected for lack of an open price."""
        opens = {k: float(v) for k, v in dict(opens).items() if v == v}
        rejected = self._fill("opg", opens)
        self.st["last_prices"].update(opens)
        self._save()
        return rejected

    def settle(self, closes: pd.Series | dict, opens: pd.Series | dict | None = None) -> list[str]:
        """Fill open MOO orders at ``opens`` (rejected without one), then MOC orders
        at ``closes``, and mark the book at the close. Returns rejected symbols."""
        rejected = self._fill("opg", {k: float(v) for k, v in dict(opens if opens is not None else {}).items()
                                             if v == v})
        closes = dict(closes)
        rejected += self._fill("cls", closes)
        self.st["last_prices"].update({k: float(v) for k, v in closes.items()})
        self._save()
        return rejected
