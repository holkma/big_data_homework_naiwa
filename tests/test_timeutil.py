import unittest

import pandas as pd

from src.timeutil import assign_trade_date, assign_trade_date_vec


class TradingDayTests(unittest.TestCase):
    dates = pd.to_datetime(["2026-09-11", "2026-09-14", "2026-09-15"])

    def test_before_close(self):
        self.assertEqual(assign_trade_date(pd.Timestamp("2026-09-11 14:59"), self.dates), self.dates[0])

    def test_at_close(self):
        self.assertEqual(assign_trade_date(pd.Timestamp("2026-09-11 15:00"), self.dates), self.dates[1])

    def test_weekend(self):
        self.assertEqual(assign_trade_date(pd.Timestamp("2026-09-12 12:00"), self.dates), self.dates[1])

    def test_timezone_and_calendar_end(self):
        times = pd.Series(pd.to_datetime(["2026-09-11 07:00", "2026-09-15 07:30", None], utc=True))
        result = assign_trade_date_vec(times, self.dates)
        self.assertEqual(result.iloc[0], self.dates[1])
        self.assertTrue(result.iloc[1:].isna().all())
