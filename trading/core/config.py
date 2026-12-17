"""Production configuration: one YAML file describes one trading account.

Unknown keys are rejected so a typo cannot silently disable a safety limit.
Imports nothing from the project except ``trading.core``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from .risk import RiskLimits


def _strict(cls, d: dict | None, where: str):
    d = dict(d or {})
    unknown = set(d) - set(cls.__dataclass_fields__)
    if unknown:
        raise ValueError(f"Unknown keys in '{where}': {sorted(unknown)}")
    return cls(**d)


@dataclass
class BrokerConfig:
    name: str = "alpaca"          # registered broker: alpaca | sim
    mode: str = "paper"           # paper | live  (live also needs the env confirmation)
    sim_state_file: str = "trading/state/sim_broker.json"
    sim_starting_cash: float = 10_000.0


@dataclass
class StrategyConfig:
    name: str = "trend_vol"
    params: dict = field(default_factory=dict)
    universe: str | None = None   # None = the strategy's default


@dataclass
class CapitalConfig:
    #: share of account equity this strategy may use
    fraction: float = 1.0
    #: hard dollar cap on the capital the strategy trades (None = no cap)
    max_capital: float | None = 10_000.0


@dataclass
class OrderConfig:
    whole_shares: bool = True     # MOC orders on Alpaca do not support fractional quantities
    #: how the pre-close phase trades: "moc" = market-on-close auction orders (fill at
    #: the close); "market" = plain market orders sent in the pre-close window (fill
    #: within seconds). Alpaca paper does not fill MOC orders reliably (24 of 25
    #: expired on 2026-12-16), so Alpaca accounts use "market"; the simulator only
    #: models "moc".
    close_order: str = "moc"
    min_order_notional: float = 25.0
    #: a single order above this aborts the whole run (fat-finger guard)
    max_order_notional: float = 5_000.0
    #: total traded notional / capital above this aborts the run
    max_turnover: float = 2.05
    #: skip trades smaller than this fraction of capital (avoids churn from drift)
    min_weight_change: float = 0.005
    allow_short: bool = False


@dataclass
class CheckConfig:
    kill_switch_file: str = "trading/state/KILL"
    #: the latest close used for signals must be the previous trading session
    require_previous_session_data: bool = True
    #: minutes before the close the pre-close phase may start / must finish
    pre_close_window_start_min: int = 60
    pre_close_cutoff_min: int = 12    # Alpaca accepts MOC orders until 15:50 ET
    post_close_delay_min: int = 20
    #: minutes before the open the pre-open phase may start / must finish
    pre_open_window_start_min: int = 30
    pre_open_cutoff_min: int = 3      # Alpaca accepts market-on-open (OPG) orders until 9:28 ET


PHASES = ("pre_open", "pre_close", "post_close")


@dataclass
class ScheduleConfig:
    #: phases this account runs; pre_open (market-on-open orders) is opt-in
    phases: list = field(default_factory=lambda: ["pre_close", "post_close"])


@dataclass
class RetireConfig:
    """Hard decommission: once breached the account liquidates and stays retired
    until a human runs ``retire off``. Fractions of the sleeve; None = off."""
    #: loss from the sleeve's starting capital (first post-close)
    max_loss: float | None = None
    #: drawdown from the sleeve's peak capital
    max_drawdown: float | None = None


@dataclass
class GoLiveConfig:
    """Checked before any real-money broker is built (``broker.mode: live``), on top of
    the environment confirmation: a paper account must have a clean, long enough record."""
    #: the paper (or simulated) account whose record qualifies this account; None = live refused
    paper_record_account: str | None = None
    min_paper_sessions: int = 21
    max_paper_drawdown: float = 0.15


@dataclass
class TradingConfig:
    account_name: str = "paper-main"
    broker: BrokerConfig = field(default_factory=BrokerConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    capital: CapitalConfig = field(default_factory=CapitalConfig)
    risk: RiskLimits = field(default_factory=RiskLimits)
    orders: OrderConfig = field(default_factory=OrderConfig)
    checks: CheckConfig = field(default_factory=CheckConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    retire: RetireConfig = field(default_factory=RetireConfig)
    go_live: GoLiveConfig = field(default_factory=GoLiveConfig)
    state_dir: str = "trading/state"
    alert_webhook_env: str = "TRADING_ALERT_WEBHOOK"

    @classmethod
    def from_dict(cls, d: dict) -> "TradingConfig":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown top-level keys: {sorted(unknown)}")
        return cls(
            account_name=d.get("account_name", "paper-main"),
            broker=_strict(BrokerConfig, d.get("broker"), "broker"),
            strategy=_strict(StrategyConfig, d.get("strategy"), "strategy"),
            capital=_strict(CapitalConfig, d.get("capital"), "capital"),
            risk=RiskLimits.from_dict(d.get("risk")),
            orders=_strict(OrderConfig, d.get("orders"), "orders"),
            checks=_strict(CheckConfig, d.get("checks"), "checks"),
            schedule=_strict(ScheduleConfig, d.get("schedule"), "schedule"),
            retire=_strict(RetireConfig, d.get("retire"), "retire"),
            go_live=_strict(GoLiveConfig, d.get("go_live"), "go_live"),
            state_dir=d.get("state_dir", "trading/state"),
            alert_webhook_env=d.get("alert_webhook_env", "TRADING_ALERT_WEBHOOK"),
        )

    @classmethod
    def load(cls, path: str | Path) -> "TradingConfig":
        cfg = cls.from_dict(yaml.safe_load(Path(path).read_text()))
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.broker.mode not in ("paper", "live"):
            raise ValueError("broker.mode must be 'paper' or 'live'")
        if not 0 < self.capital.fraction <= 1:
            raise ValueError("capital.fraction must be in (0, 1]")
        if self.orders.close_order not in ("moc", "market"):
            raise ValueError("orders.close_order must be 'moc' or 'market'")
        if self.orders.close_order == "market" and self.broker.name == "sim":
            raise ValueError("the simulator fills only at the close: use orders.close_order: moc")
        if self.orders.max_order_notional <= 0:
            raise ValueError("orders.max_order_notional must be positive")
        bad = set(self.schedule.phases) - set(PHASES)
        if bad or not self.schedule.phases:
            raise ValueError(f"schedule.phases must be a non-empty subset of {PHASES}; got {self.schedule.phases}")
        for k in ("max_loss", "max_drawdown"):
            v = getattr(self.retire, k)
            if v is not None and not 0 < v < 1:
                raise ValueError(f"retire.{k} must be in (0, 1) or null")
        if self.go_live.min_paper_sessions < 1 or not 0 < self.go_live.max_paper_drawdown < 1:
            raise ValueError("go_live.min_paper_sessions must be >= 1 and max_paper_drawdown in (0, 1)")
        if self.risk.max_gross_exposure > 1.0 + 1e-9:
            raise ValueError("leverage (risk.max_gross_exposure > 1) is not allowed in production")

    def to_dict(self) -> dict:
        return asdict(self)
