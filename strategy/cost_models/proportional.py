from __future__ import annotations

from .base_cost_model import BaseCostModel, register_cost_model


@register_cost_model("proportional")
class ProportionalCostModel(BaseCostModel):
    """Cost proportional to traded notional: ``bps * |w_after - w_before|``.

    Flipping from +1 to -1 trades two units of notional, so it costs twice
    as much as opening a position from flat. ``fixed_bps`` charges the same
    for both, which understates the cost of always-in-the-market signals.
    """

    def __init__(self, bps: float = 10.0):
        self.bps = float(bps)

    def cost_per_step(self, position_before: float, position_after: float) -> float:
        return self.bps / 10_000.0 * abs(float(position_after) - float(position_before))
