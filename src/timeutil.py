"""Map post publication timestamps to the project's trading days."""

import numpy as np
import pandas as pd

from config import TIME_ZONE


def _local_naive(values):
    index = pd.DatetimeIndex(values)
    if index.tz is not None:
        return index.tz_convert(TIME_ZONE).tz_localize(None)
    return index


def assign_trade_date_vec(series: pd.Series, trade_dates: pd.DatetimeIndex) -> pd.Series:
    """Map 15:00 and later or nontrading dates forward. Return NaT beyond the calendar.

    Naive timestamps are interpreted as Beijing time. Aware timestamps are
    converted to Beijing time first. Output days are timezone-naive midnights.
    """
    dates = _local_naive(trade_dates).normalize().as_unit("ns")
    if dates.hasnans or not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError("trade_dates must be sorted, unique, and nonmissing")
    stamps = _local_naive(series)
    cutoffs = stamps.normalize() + pd.to_timedelta((stamps.hour >= 15).astype(int), unit="D")
    positions = dates.searchsorted(cutoffs)
    valid = stamps.notna() & (positions < len(dates))
    result = np.full(len(series), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    result[valid] = dates.to_numpy()[positions[valid]]
    return pd.Series(result, index=series.index, name="trade_date")


def assign_trade_date(ts: pd.Timestamp, trade_dates: pd.DatetimeIndex) -> pd.Timestamp:
    """Return the attributed trading date for one timestamp."""
    return assign_trade_date_vec(pd.Series([ts]), trade_dates).iloc[0]
