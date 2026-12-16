"""Archived strategies from ``strategy/library/flow_anomalies.py``.

Their 2018+ holdout Sharpe was below 0.30 in every tested configuration
(rule in docs/research/FINDINGS.md section 8). Kept registered so suites
v3-v5 stay reproducible; hidden from ``alpha list`` unless ``--all``.
"""
from __future__ import annotations

from ..flow_anomalies import (  # noqa: F401
    _OvernightMomentum,
    register_strategy,
)


@register_strategy("overnight_momentum_ls")
class OvernightMomentumLS(_OvernightMomentum):
    archived = True
    long_short = True
    description = ("Monthly: long top / short bottom decile of cumulative overnight returns "
                   "(t-252..t-21), dollar neutral.")
