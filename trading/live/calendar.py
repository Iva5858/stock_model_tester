"""NYSE session calendar and US/Eastern clock helpers.

Used by the local simulator (which has no broker calendar) and by the deploy
layer's schedulers (trader phases, research agent, watchdog). Full-day
holidays only; early closes (13:00 ET) are treated as 16:00, which only
matters for the simulator (Alpaca supplies the real calendar).
"""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay,
                                    USMartinLutherKingJr, USMemorialDay, USPresidentsDay,
                                    USThanksgivingDay, nearest_workday)

ET = ZoneInfo("America/New_York")


class _NYSE(AbstractHolidayCalendar):
    rules = [
        Holiday("NewYearsDay", month=1, day=1, observance=nearest_workday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("USIndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


def is_session(day: dt.date) -> bool:
    if day.weekday() >= 5:
        return False
    hol = _NYSE().holidays(start=pd.Timestamp(day), end=pd.Timestamp(day))
    return len(hol) == 0


def previous_session(day: dt.date) -> dt.date:
    d = day - dt.timedelta(days=1)
    while not is_session(d):
        d -= dt.timedelta(days=1)
    return d


def now_et() -> dt.datetime:
    return dt.datetime.now(ET).replace(tzinfo=None)
