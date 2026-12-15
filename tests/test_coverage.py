import unittest

import pandas as pd

from src.coverage import measure


class CoverageTests(unittest.TestCase):
    def test_grid_does_not_lose_stock_days_without_posts(self):
        posts = pd.DataFrame({"symbol": ["600519", "600519", "600519"],
                              "ts": pd.to_datetime(["2026-09-11 15:00", "2026-09-12 12:00", "2026-09-14 16:00"])})
        days = pd.to_datetime(["2026-09-11", "2026-09-14", "2026-09-15"])
        result = measure(posts, days, ["600519", "600000"], "2026-09-11", "2026-09-14")
        self.assertEqual(result["raw_posts_assigned_to_window"], 2)
        self.assertEqual(result["trading_day_coverage"], 0.5)
        self.assertEqual(result["is_missing_rate"], 0.75)
