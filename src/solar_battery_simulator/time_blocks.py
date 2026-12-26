"""Network tariff time blocks (časovni bloki) from interval timestamps.

The schedule applies from 1 January 2027: Annex 2, chapter 3 of the network charge methodology
act, as amended by AGEN-RS on 29 September 2025. It is applied to the calendar dates of the
data, whatever year that is.
"""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd

from solar_battery_simulator.data_readers import interval_starts

HIGH_SEASON_MONTHS = (11, 12, 1, 2)

# Block per day type: (high-season workday, high-season work-free day,
#                      low-season workday, low-season work-free day)
_NIGHT = (3, 4, 5, 5)  # 00-06 and 22-24
_PEAK = (1, 3, 3, 4)  # 06-12 and 17-20
_MIDDAY = (2, 4, 4, 5)  # 12-17
_EVENING = (2, 3, 3, 4)  # 20-22
_BLOCK_BY_HOUR = np.array(
    [_NIGHT] * 6 + [_PEAK] * 6 + [_MIDDAY] * 5 + [_PEAK] * 3 + [_EVENING] * 2 + [_NIGHT] * 2
)


def easter_sunday(year: int) -> datetime.date:
    """Gregorian Easter Sunday (anonymous Gregorian / Meeus algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month, day = divmod(h + m - 7 * n + 114, 31)
    return datetime.date(year, month, day + 1)


def slovenian_holidays(year: int) -> set[datetime.date]:
    """Work-free days in Slovenia (dela prosti dnevi) for the given year."""
    fixed = [
        (1, 1),  # New Year
        (1, 2),  # New Year (second day)
        (2, 8),  # Prešeren Day
        (4, 27),  # Day of Uprising Against Occupation
        (5, 1),  # Labour Day
        (5, 2),  # Labour Day
        (6, 25),  # Statehood Day
        (8, 15),  # Assumption Day
        (10, 31),  # Reformation Day
        (11, 1),  # Remembrance Day
        (12, 25),  # Christmas
        (12, 26),  # Independence and Unity Day
    ]
    days = {datetime.date(year, m, d) for m, d in fixed}
    easter = easter_sunday(year)
    days |= {
        easter,  # Easter Sunday
        easter + datetime.timedelta(days=1),  # Easter Monday
        easter + datetime.timedelta(days=49),  # Whit Sunday
    }
    return days


def transmission_blocks(interval_ends: pd.Series) -> np.ndarray:
    """Time block (1-5) of each 15-minute interval, decided by the local time it starts.

    Args:
        interval_ends: Consumption labels: interval ends in local time (with DST).
    """
    start = interval_starts(interval_ends)
    holidays = set().union(*(slovenian_holidays(int(y)) for y in start.dt.year.unique()))
    work_free = ((start.dt.weekday >= 5) | start.dt.date.isin(holidays)).to_numpy()
    low_season = ~start.dt.month.isin(HIGH_SEASON_MONTHS).to_numpy()
    day_type = 2 * low_season.astype(int) + work_free.astype(int)
    return np.asarray(_BLOCK_BY_HOUR[start.dt.hour.to_numpy(), day_type], dtype=int)
