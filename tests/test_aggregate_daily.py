"""Unit tests for 马同学's daily sentiment aggregation."""

from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

from src.aggregate_daily import OUTPUT_COLUMNS, aggregate_daily, pseudo_score_posts


def _dates(n: int = 7) -> pd.DatetimeIndex:
    # consecutive trading days, enough to test 5-day rolling windows
    return pd.bdate_range("2026-12-01", periods=n)


def _scored() -> pd.DataFrame:
    dates = _dates()
    rows = []
    # Symbol A: day1 3 posts with known values, day3 1 post, day7 2 posts
    for i, (sent, score, read) in enumerate([(2, 0.8, 9), (2, 0.6, -1), (0, -0.6, 4)]):
        rows.append(("600519", dates[0], sent, score, read, f"a1-{i}"))
    rows.append(("600519", dates[2], 2, 0.5, 0, "a2-0"))
    rows.append(("600519", dates[6], 2, 0.4, 10, "a3-0"))
    rows.append(("600519", dates[6], 1, 0.0, -1, "a3-1"))
    # Symbol C: every day one positive post, to test ma5 / diff / chg5
    for i, d in enumerate(dates):
        rows.append(("000001", d, 2, 0.5, i, f"c-{i}"))
    frame = pd.DataFrame(rows, columns=["symbol", "trade_date", "sentiment", "score", "read_cnt", "post_id"])
    frame["trade_date"] = pd.to_datetime(frame["trade_date"])
    return frame


class AggregateDailyTests(unittest.TestCase):
    def setUp(self):
        self.dates = _dates()
        self.out = aggregate_daily(
            _scored(), self.dates, symbols=["600519", "000001", "300750"],
            start_date="2026-12-01", end_date="2026-12-09",
        )

    def test_columns_and_complete_grid(self):
        self.assertEqual(list(self.out.columns), OUTPUT_COLUMNS)
        self.assertEqual(len(self.out), 3 * len(self.dates))
        self.assertFalse(self.out.duplicated(["symbol", "trade_date"]).any())
        self.assertTrue(self.out["trade_date"].isin(self.dates).all())
        self.assertEqual(self.out["n_posts"].dtype, np.dtype("int32"))
        self.assertEqual(self.out["is_missing"].dtype, np.dtype("bool"))

    def test_metrics_for_known_day(self):
        row = self.out[(self.out["symbol"] == "600519") & (self.out["trade_date"] == self.dates[0])].iloc[0]
        self.assertEqual(row["n_posts"], 3)
        self.assertAlmostEqual(row["sent_mean"], (2 - 1) / 3, places=6)
        # weights: read 9 ->10, read -1 ->0.5, read 4 ->5
        expected_wmean = (10 * 0.8 + 0.5 * 0.6 + 5 * (-0.6)) / 15.5
        self.assertAlmostEqual(row["sent_wmean"], expected_wmean, places=6)
        scores = np.array([0.8, 0.6, -0.6])
        self.assertAlmostEqual(row["sent_std"], float(np.std(scores, ddof=1)), places=6)
        probs = np.array([2 / 3, 0.0, 1 / 3])
        expected_entropy = -sum(p * math.log(p) for p in probs if p > 0)
        self.assertAlmostEqual(row["sent_entropy"], expected_entropy, places=6)
        self.assertAlmostEqual(row["log_posts"], math.log(4), places=6)
        self.assertFalse(row["is_missing"])

    def test_zero_post_day_is_missing_not_zero(self):
        row = self.out[(self.out["symbol"] == "600519") & (self.out["trade_date"] == self.dates[1])].iloc[0]
        self.assertEqual(row["n_posts"], 0)
        self.assertTrue(row["is_missing"])
        for col in ["sent_mean", "sent_wmean", "sent_std", "sent_entropy",
                    "log_posts", "posts_chg5", "sent_ma5", "sent_diff"]:
            self.assertTrue(pd.isna(row[col]), msg=f"{col} should be NaN on zero-post day")
        # symbol with no posts at all
        empty = self.out[self.out["symbol"] == "300750"]
        self.assertTrue(empty["is_missing"].all())
        self.assertTrue((empty["n_posts"] == 0).all())
        self.assertTrue(empty.drop(columns=["symbol", "trade_date", "n_posts", "is_missing"]).isna().all().all())

    def test_single_post_day_std_nan_entropy_zero(self):
        row = self.out[(self.out["symbol"] == "600519") & (self.out["trade_date"] == self.dates[2])].iloc[0]
        self.assertEqual(row["n_posts"], 1)
        self.assertAlmostEqual(row["sent_mean"], 1.0)
        self.assertAlmostEqual(row["sent_wmean"], 0.5)  # read_cnt=0 -> weight 1
        self.assertTrue(pd.isna(row["sent_std"]))
        self.assertEqual(row["sent_entropy"], 0.0)
        self.assertAlmostEqual(row["log_posts"], math.log(2))

    def test_rolling_rules(self):
        # posts_chg5 finite only from day 6 onward; day7 for 600519: prev 5 days [0,1,0,0,0] mean 0.2
        a = self.out[self.out["symbol"] == "600519"].reset_index(drop=True)
        c = self.out[self.out["symbol"] == "000001"].reset_index(drop=True)
        self.assertTrue(c.loc[:3, "posts_chg5"].isna().all())
        self.assertTrue(a.loc[:5, "posts_chg5"].isna().all())
        self.assertAlmostEqual(a.loc[6, "posts_chg5"], 2 / 0.2 - 1, places=6)
        # sent_ma5: first 4 NaN for symbol with daily posts; day5 = mean of first 5 = 1.0
        self.assertTrue(c.loc[:3, "sent_ma5"].isna().all())
        self.assertAlmostEqual(c.loc[4, "sent_ma5"], 1.0, places=6)
        self.assertTrue(pd.isna(c.loc[4, "sent_diff"]))
        self.assertAlmostEqual(c.loc[5, "sent_diff"], 0.0, places=6)
        # missing day has NaN ma5, and rolling window with NaN needs 5 valid values again
        self.assertTrue(pd.isna(a.loc[1, "sent_ma5"]))
        self.assertTrue(pd.isna(a.loc[5, "sent_ma5"]))

    def test_pseudo_scoring_schema_and_signal(self):
        posts = pd.DataFrame({
            "post_id": ["p1", "p2", "p3"],
            "symbol": ["600519", "600519", "000001"],
            "trade_date": pd.to_datetime(["2026-12-01", "2026-12-01", "2026-12-02"]),
            "title": ["公司发布利好明天涨停", "业绩暴雷跌停风险", "今天天气不错"],
        })
        scored = pseudo_score_posts(posts)
        self.assertEqual(scored["sentiment"].tolist(), [2, 0, 1])
        self.assertAlmostEqual(float(scored["score"].iloc[0]), 0.6, places=6)
        self.assertAlmostEqual(float(scored["score"].iloc[1]), -0.6, places=6)
        self.assertAlmostEqual(float(scored["score"].iloc[2]), 0.0, places=6)
        agg = aggregate_daily(scored, pd.to_datetime(["2026-12-01", "2026-12-02"]),
                              symbols=["600519", "000001"])
        self.assertEqual(len(agg), 4)


if __name__ == "__main__":
    unittest.main()
