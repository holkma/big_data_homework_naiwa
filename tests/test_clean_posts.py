"""Unit tests for 马同学's cleaning pipeline."""

from __future__ import annotations

import hashlib
import unittest

import numpy as np
import pandas as pd

from src.clean_posts import POSTS_COLUMNS, clean_posts, normalize_text, parse_count, parse_publish_times, profile_raw


def _calendar() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime([
        "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07",
    ]))


def _raw() -> pd.DataFrame:
    tz = "Asia/Shanghai"
    rows = [
        # duplicate pair on same day/author: earlier 09:00 must stay
        ("600519", "2026-12-01 10:00", "贵州茅台今天放量上涨", "aaa", 100, 5, 1, "2026-12-02 09:00"),
        ("600519", "2026-12-01 09:00", "贵州茅台今天放量上涨", "aaa", 90, 4, 1, "2026-12-02 09:00"),
        # ad
        ("600519", "2026-12-01 11:00", "加微信免费带牛股", "bbb", 10, 0, 1, "2026-12-02 09:00"),
        # too short spam
        ("600519", "2026-12-01 11:05", "哈哈", "ccc", 3, 1, 1, "2026-12-02 09:00"),
        # whitelisted short finance post
        ("600519", "2026-12-01 11:10", "涨停", "ddd", 30, 2, 1, "2026-12-02 09:00"),
        # after 15:00 -> next trading day
        ("600519", "2026-12-01 15:01", "盘后复盘明天继续看多", "eee", 50, 6, 2, "2026-12-02 09:00"),
        # Saturday -> next Monday 2026-12-07
        ("000001", "2026-12-05 10:00", "周末消息面点评银行股", "fff", 20, 3, 1, "2026-12-07 09:00"),
        # outside window (before start)
        ("000001", "2026-11-30 10:00", "窗口之外的旧帖子不要", "ggg", 80, 1, 1, "2026-12-02 09:00"),
        # count normalisation & URL/emoji/@ normalisation
        ("000001", "2026-12-02 10:30", "１.２万阅读 @张三 看这里 https://x.com 😂 平安银行走势分析", "hhh", "1.2万", "3,400", 1, "2026-12-02 09:00"),
        # missing timestamp
        ("000001", None, "时间缺失的帖子应当剔除", "iii", 5, 1, 1, "2026-12-02 09:00"),
    ]
    frame = pd.DataFrame(rows, columns=[
        "symbol", "ts", "title_raw", "author_hash", "read_cnt", "comment_cnt", "page", "crawl_ts",
    ])
    frame["ts"] = pd.to_datetime(frame["ts"]).dt.tz_localize(tz)
    frame["crawl_ts"] = pd.to_datetime(frame["crawl_ts"]).dt.tz_localize(tz)
    return frame


class CleanPostsTests(unittest.TestCase):
    def setUp(self):
        self.raw = _raw()
        self.posts, self.log = clean_posts(
            self.raw, _calendar(), start_date="2026-12-01", end_date="2026-12-07"
        )

    def test_output_columns_and_types(self):
        self.assertEqual(list(self.posts.columns), POSTS_COLUMNS)
        self.assertFalse(self.posts["ts"].isna().any())
        self.assertFalse(self.posts["trade_date"].isna().any())
        self.assertTrue(set(self.posts["trade_date"]).issubset(set(_calendar())))

    def test_log_reconciles_with_original(self):
        self.assertEqual(int(self.log["removed"].sum()) + len(self.posts), len(self.raw))
        self.assertEqual(int(self.log["remaining"].iloc[-1]), len(self.posts))
        self.assertEqual(self.log["removed_ratio"].iloc[0], 0.0)
        self.assertGreaterEqual((self.log["removed"] >= 0).all(), True)
        # every step appears in fixed order
        steps = self.log["step"].tolist()
        self.assertEqual(steps[0], "原始")
        self.assertIn("4 去重", steps)
        self.assertIn("5 广告", steps)
        self.assertIn("6 灌水", steps)

    def test_dedup_keeps_earliest(self):
        kept = self.posts[self.posts["title_raw"] == "贵州茅台今天放量上涨"]
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept.iloc[0]["ts"].hour, 9)
        expected_id = hashlib.md5(
            "贵州茅台今天放量上涨|2026-12-01|aaa".encode("utf-8")
        ).hexdigest()
        self.assertEqual(kept.iloc[0]["post_id"], expected_id)

    def test_ads_short_and_whitelist(self):
        titles = set(self.posts["title_raw"])
        self.assertNotIn("加微信免费带牛股", titles)
        self.assertNotIn("哈哈", titles)
        self.assertIn("涨停", titles)

    def test_time_window_and_trade_date_mapping(self):
        self.assertNotIn("窗口之外的旧帖子不要", set(self.posts["title_raw"]))
        self.assertNotIn("时间缺失的帖子应当剔除", set(self.posts["title_raw"]))
        after_close = self.posts[self.posts["title_raw"] == "盘后复盘明天继续看多"].iloc[0]
        self.assertEqual(after_close["trade_date"], pd.Timestamp("2026-12-02"))
        weekend = self.posts[self.posts["title_raw"] == "周末消息面点评银行股"].iloc[0]
        self.assertEqual(weekend["trade_date"], pd.Timestamp("2026-12-07"))

    def test_text_normalisation_tokens_and_counts(self):
        row = self.posts[self.posts["title_raw"].str.contains("万阅读")].iloc[0]
        self.assertNotIn("http", row["title"])
        self.assertNotIn("@", row["title"])
        self.assertNotIn("\U0001F602", row["title"])
        self.assertIn("银行", row["tokens"])
        self.assertGreater(len(row["tokens"].split()), 1)
        self.assertFalse(row["is_ad"])
        self.assertFalse(row["is_short"])

    def test_parse_helpers(self):
        self.assertEqual(parse_count("1.2万"), 12000)
        self.assertEqual(parse_count("3,400"), 3400)
        self.assertEqual(parse_count(None), -1)
        ref = pd.Series([pd.Timestamp("2026-12-02 12:00", tz="Asia/Shanghai")])
        parsed = parse_publish_times(pd.Series(["3小时前", "今天 14:32", "昨天", "刚刚"]),
                                     pd.Series([ref.iloc[0]] * 4))
        self.assertEqual(parsed.iloc[0], pd.Timestamp("2026-12-02 09:00", tz="Asia/Shanghai"))
        self.assertEqual(parsed.iloc[1], pd.Timestamp("2026-12-02 14:32", tz="Asia/Shanghai"))
        self.assertEqual(parsed.iloc[2], pd.Timestamp("2026-12-01 00:00", tz="Asia/Shanghai"))
        self.assertEqual(parsed.iloc[3], ref.iloc[0])

    def test_profile_raw_six_metrics(self):
        profile = profile_raw(self.raw)
        labels = " ".join(profile["指标"].tolist())
        for expected in ("行", "列", "时间跨度", "缺失", "重复行", "类型"):
            self.assertIn(expected, labels)


if __name__ == "__main__":
    unittest.main()
