# -*- coding: utf-8 -*-
"""timeutil 单测：pytest tests/ 直接跑。"""
import pandas as pd
import pytest

from src.timeutil import assign_trade_date, assign_trade_date_vec

CAL = pd.DatetimeIndex(
    pd.to_datetime(
        ["2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15"]
    )
)


def test_before_close_same_day():
    assert assign_trade_date("2026-12-11 14:59:00", CAL) == pd.Timestamp("2026-12-11")


def test_at_close_next_trading_day():
    assert assign_trade_date("2026-12-11 15:00:00", CAL) == pd.Timestamp("2026-12-14")


def test_weekend_rolls_to_monday():
    # 2026-12-12 是周六
    assert assign_trade_date("2026-12-12 10:00:00", CAL) == pd.Timestamp("2026-12-14")


def test_nat_returns_nat():
    assert pd.isna(assign_trade_date(pd.NaT, CAL))


def test_vectorized_matches_scalar():
    s = pd.Series(
        pd.to_datetime(
            [
                "2026-12-11 09:31:00",
                "2026-12-11 15:00:01",
                "2026-12-13 20:00:00",
                "2026-12-15 00:10:00",
            ]
        )
    )
    got = assign_trade_date_vec(s, CAL).tolist()
    want = [assign_trade_date(x, CAL) for x in s]
    assert got == want


def test_out_of_range_returns_nat():
    assert pd.isna(assign_trade_date("2027-06-01 10:00:00", CAL))
