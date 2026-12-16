"""Alpaca adapter (alpaca-py). Paper trading unless two independent switches agree.

Real-money trading needs BOTH ``broker.mode: live`` in the YAML config AND
the environment variable ``TRADING_LIVE_CONFIRM=I_ACCEPT_REAL_MONEY_RISK``.
Keys come from the environment (``ALPACA_API_KEY`` / ``ALPACA_SECRET_KEY``,
loaded from ``trading/deploy/.secrets.env``, which is git-ignored); paper
and live keys are different on Alpaca, so a paper key cannot move real money.

Orders are market-on-close (``time_in_force=cls``), matching the backtest's
"decide on yesterday's close, trade at today's close" timing. Alpaca takes
MOC orders until 15:50 ET; they cannot be fractional, so quantities are
whole shares.
"""
from __future__ import annotations

import datetime as dt
import os
from zoneinfo import ZoneInfo

from trading.core.orders import OrderIntent

from .broker import (LIVE_CONFIRM_ENV, LIVE_CONFIRM_VALUE, AccountInfo, BaseBroker, SessionInfo,
                     register_broker)

ET = ZoneInfo("America/New_York")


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

    def positions(self) -> dict[str, float]:
        return {p.symbol: float(p.qty) for p in self.client.get_all_positions()}

    def session(self) -> SessionInfo:
        from alpaca.trading.requests import GetCalendarRequest

        now = dt.datetime.now(ET).replace(tzinfo=None)
        today = now.date()
        cal = self.client.get_calendar(GetCalendarRequest(start=today - dt.timedelta(days=10), end=today))
        days = {c.date: c for c in cal}
        prev = max((d for d in days if d < today), default=None)
        if today in days:
            close = days[today].close
            close = close.replace(tzinfo=None) if close.tzinfo is None else close.astimezone(ET).replace(tzinfo=None)
            return SessionInfo(True, now, close, prev)
        return SessionInfo(False, now, None, prev)

    def submit_moc(self, orders: list[OrderIntent], tag: str) -> list[str]:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        ids = []
        for i, o in enumerate(orders):
            if o.qty != int(o.qty):
                raise ValueError(f"MOC orders must be whole shares: {o}")
            req = MarketOrderRequest(symbol=o.symbol, qty=int(o.qty),
                                     side=OrderSide.BUY if o.side == "buy" else OrderSide.SELL,
                                     time_in_force=TimeInForce.CLS,
                                     client_order_id=f"{tag}-{i}-{o.symbol}"[:48])
            ids.append(str(self.client.submit_order(order_data=req).id))
        return ids

    def open_orders(self) -> list[dict]:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        out = self.client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))
        return [{"id": str(o.id), "symbol": o.symbol, "side": str(o.side), "qty": float(o.qty or 0),
                 "type": str(o.order_type), "tif": str(o.time_in_force)} for o in out]

    def cancel_all(self) -> int:
        res = self.client.cancel_orders()
        return len(res or [])

    def place_protective_stop(self, symbol: str, qty: float, stop_price: float, tag: str) -> str | None:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import StopOrderRequest

        if qty <= 0 or qty != int(qty):
            return None
        req = StopOrderRequest(symbol=symbol, qty=int(qty), side=OrderSide.SELL, time_in_force=TimeInForce.GTC,
                               stop_price=round(stop_price, 2), client_order_id=f"{tag}-stop-{symbol}"[:48])
        return str(self.client.submit_order(order_data=req).id)
