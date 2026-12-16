"""Archived strategies from ``strategy/library/earnings.py``.

Their 2018+ holdout Sharpe was below 0.30 in every tested configuration
(rule in docs/research/FINDINGS.md section 8). Kept registered so suites
v3-v5 stay reproducible; hidden from ``alpha list`` unless ``--all``.
"""
from __future__ import annotations

from ..earnings import (  # noqa: F401
    _EarningsDriftBase,
    register_strategy,
)


@register_strategy("earnings_drift_ls")
class EarningsDriftLS(_EarningsDriftBase):
    archived = True
    description = ("Long EAR above the trailing 80th percentile, short below the 20th; hold 60 sessions; "
                   "0.5 / 0.5 dollar neutral (an empty leg stays at 0).")
    long_short = True
