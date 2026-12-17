"""Alpaca adapter (alpaca-py). Paper trading unless two independent switches agree.

Real-money trading needs BOTH ``broker.mode: live`` in the YAML config AND
the environment variable ``TRADING_LIVE_CONFIRM=I_ACCEPT_REAL_MONEY_RISK``.
Keys come from the environment (``ALPACA_API_KEY`` / ``ALPACA_SECRET_KEY``,
loaded from ``trading/deploy/.secrets.env``, which is git-ignored); paper
and live keys are different on Alpaca, so a paper key cannot move real money.

Orders are auction orders: market-on-close (``time_in_force=cls``), matching
the backtest's "decide on yesterday's close, trade at today's close" timing,
or market-on-open (``opg``) for accounts with a pre-open phase. Alpaca takes
MOC orders until 15:50 ET; auction orders cannot be fractional, so
quantities are whole shares.

Alpaca paper does not fill MOC orders reliably (24 of 25 expired unfilled on
2026-12-16) and live accounts only get MOC with Alpaca's premium routing, so
Alpaca accounts set ``orders.close_order: market``: the pre-close phase then
sends plain market day orders (``tif="day"``) in its window instead.
"""
from __future__ import annotations

import datetime as dt
import os

from trading.core.orders import OrderIntent

from .broker import (LIVE_CONFIRM_ENV, LIVE_CONFIRM_VALUE, AccountInfo, BaseBroker, SessionInfo,
                     register_broker)
from .calendar import ET, now_et


def unfilled_orders(orders, account: str) -> list[dict]:
    """The orders (alpaca-py ``Order`` objects) with client id ``{account}-*`` that ended
    expired or rejected; protective stops (``{account}-stop-*``) are not trades."""
    out = []
    for o in orders:
        cid = str(o.client_order_id or "")
        status = getattr(o.status, "value", str(o.status))
        if (cid.startswith(f"{account}-") and not cid.startswith(f"{account}-stop-")
                and status in ("expired", "rejected")):
            out.append({"symbol": AlpacaBroker._from_alpaca(o.symbol), "status": status,
                        "qty": float(o.qty or 0), "filled_qty": float(o.filled_qty or 0)})
    return out


@register_broker("alpaca")
class AlpacaBroker(BaseBroker):
    def __init__(self, mode: str = "paper"):
        from alpaca.trading.client import TradingClient

        if mode not in ("paper", "live"):
            raise ValueError("mode must be paper or live")
        if mode == "live" and os.environ.get(LIVE_CONFIRM_ENV) != LIVE_CONFIRM_VALUE:
            raise PermissionError(
                f"Live trading refused: set {LIVE_CONFIRM_ENV}={LIVE_CONFIRM_VALUE} in the environment "
                "in addition to broker.mode: live.")
        key, secret = os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_SECRET_KEY")
        if not key or not secret:
            raise PermissionError("ALPACA_API_KEY / ALPACA_SECRET_KEY are not set "
                                  "(put them in trading/deploy/.secrets.env)")
        self.mode = mode
        self.is_live_money = mode == "live"
        self.client = TradingClient(key, secret, paper=(mode == "paper"))

    def account(self) -> AccountInfo:
        a = self.client.get_account()
        return AccountInfo(equity=float(a.equity), cash=float(a.cash), buying_power=float(a.buying_power),
                           trading_blocked=bool(a.trading_blocked or a.account_blocked))

    # Yahoo/this project write class shares as BRK-B; Alpaca as BRK.B.
    @staticmethod
    def _to_alpaca(sym: str) -> str:
        return sym.replace("-", ".")

    @staticmethod
    def _from_alpaca(sym: str) -> str:
        return sym.replace(".", "-")

    def positions(self) -> dict[str, float]:
        return {self._from_alpaca(p.symbol): float(p.qty) for p in self.client.get_all_positions()}

    def session(self) -> SessionInfo:
        from alpaca.trading.requests import GetCalendarRequest

        now = now_et()
        today = now.date()
        cal = self.client.get_calendar(GetCalendarRequest(start=today - dt.timedelta(days=10), end=today))
        days = {c.date: c for c in cal}
        prev = max((d for d in days if d < today), default=None)
        if today in days:
            def et(t):
                return t.replace(tzinfo=None) if t.tzinfo is None else t.astimezone(ET).replace(tzinfo=None)
            return SessionInfo(True, now, et(days[today].close), prev, et(days[today].open))
        return SessionInfo(False, now, None, prev)

    def submit(self, orders: list[OrderIntent], tag: str, tif: str = "cls") -> list[dict]:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        tif_enum = {"cls": TimeInForce.CLS, "opg": TimeInForce.OPG, "day": TimeInForce.DAY}.get(tif)
        if tif_enum is None:
            raise ValueError(f"unsupported time in force {tif!r}")
        out = []
        for i, o in enumerate(orders):
            try:
                if tif != "day" and o.qty != int(o.qty):
                    raise ValueError("auction (MOC/MOO) orders must be whole shares")
                req = MarketOrderRequest(symbol=self._to_alpaca(o.symbol), qty=int(o.qty),
                                         side=OrderSide.BUY if o.side == "buy" else OrderSide.SELL,
                                         time_in_force=tif_enum,
                                         client_order_id=f"{tag}-{i}-{o.symbol}"[:48])
                out.append({"symbol": o.symbol, "id": str(self.client.submit_order(order_data=req).id),
                            "error": None})
            except Exception as e:          # keep going: one rejection must not strand the rest
                out.append({"symbol": o.symbol, "id": None, "error": f"{type(e).__name__}: {e}"})
        return out

    def _open(self):
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest
        return self.client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500))

    def open_orders(self, prefix: str | None = None) -> list[dict]:
        return [{"id": str(o.id), "symbol": self._from_alpaca(o.symbol), "side": str(o.side),
                 "qty": float(o.qty or 0), "type": str(o.order_type), "tif": str(o.time_in_force),
                 "client_order_id": o.client_order_id}
                for o in self._open() if prefix is None or str(o.client_order_id).startswith(prefix)]

    def cancel_all(self, prefix: str | None = None) -> int:
        n = 0
        for o in self.open_orders(prefix):
            self.client.cancel_order_by_id(o["id"])
            n += 1
        return n

    def unfilled_today(self, account: str) -> list[dict]:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        start = dt.datetime.combine(now_et().date(), dt.time(0, 0), tzinfo=ET)
        closed = self.client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.CLOSED, limit=500,
                                                                after=start))
        return unfilled_orders(closed, account)

    def latest_prices(self, symbols: list[str]) -> dict[str, float]:
        """Last trades from Alpaca's data API (IEX feed on free plans). Sizing with
        live prices keeps quantities right on split days and tracks the MOC price
        better than yesterday's close."""
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockLatestTradeRequest

        if not symbols:
            return {}
        client = StockHistoricalDataClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
        out = {}
        for i in range(0, len(symbols), 200):
            chunk = [self._to_alpaca(s) for s in symbols[i:i + 200]]
            res = client.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=chunk))
            out.update({self._from_alpaca(k): float(v.price) for k, v in res.items() if v and v.price})
        return out

    def cancel_protective_stops(self, prefix: str) -> int:
        return self.cancel_all(prefix=f"{prefix}-stop-")

    def place_protective_stop(self, symbol: str, qty: float, stop_price: float, tag: str) -> str | None:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import StopOrderRequest

        if qty <= 0 or qty != int(qty):
            return None
        req = StopOrderRequest(symbol=self._to_alpaca(symbol), qty=int(qty), side=OrderSide.SELL,
                               time_in_force=TimeInForce.GTC, stop_price=round(stop_price, 2),
                               client_order_id=f"{tag}-{symbol}"[:48])
        return str(self.client.submit_order(order_data=req).id)
