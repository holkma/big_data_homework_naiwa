import unittest
from unittest.mock import patch

import pandas as pd

from src import news
from src.recover_news_times import recover_times
from src.train import date_cv_splits


class NextDayEvaluationTests(unittest.TestCase):
    def test_list_links_keep_their_own_times(self):
        body = b"""<div class="datelist"><ul>
        2026-12-11 17:18 <a href="https://example.org/1">First sample headline</a><br>
        2026-12-10 14:05 <a href="https://example.org/2">Second sample headline</a><br>
        2026-12-10 <a href="https://example.org/3">Third sample headline</a>
        </ul></div>"""
        result = news.parse_page(body, "600519", 1)
        self.assertEqual(result.ts.dt.strftime("%Y-%m-%d %H:%M").tolist(),
                         ["2026-12-11 17:18", "2026-12-10 14:05", "2026-12-10 09:30"])

    def test_sina_gb2312_page_can_contain_extended_characters(self):
        title = "特别关注镕合项目最新进展"
        self.assertRaises(UnicodeEncodeError, title.encode, "gb2312")
        page = ('<meta charset="gb2312"><div class="datelist">'
                f'<p>2026-12-11 15:01 <a>{title}</a></p></div>').encode("gb18030")
        self.assertEqual(news.parse_page(page, "600519", 1).title_raw.tolist(), [title])

    def test_historical_run_skips_newer_pages(self):
        def page(day):
            return f'<div class="datelist"><p>{day} 12:00 <a>Sample corporate headline</a></p></div>'.encode()
        with (
            patch.object(news, "SENT_END", "2026-12-12"),
            patch.object(news, "page_done", return_value=False),
            patch.object(news, "mark"), patch.object(news, "log_row"),
            patch.object(news.time, "sleep"),
            patch.object(news, "fetch", side_effect=[page("2026-12-18"), page("2026-12-11")]),
        ):
            result = news.crawl_symbol("600519", 2, None)
        self.assertEqual(result.ts.dt.strftime("%Y-%m-%d").tolist(), ["2026-12-11"])

    def test_cross_validation_keeps_sessions_together_and_purges_labels(self):
        days = pd.bdate_range("2026-11-02", periods=15)
        table = pd.DataFrame(
            [(day, symbol, end) for day, end in zip(days[:-1], days[1:]) for symbol in ("000001", "600519")],
            columns=["trade_date", "symbol", "label_end"],
        )
        folds = list(date_cv_splits(table))
        self.assertGreaterEqual(len(folds), 2)
        for train, valid in folds:
            self.assertLess(train.label_end.max(), valid.trade_date.min())
            self.assertTrue(set(train.trade_date).isdisjoint(valid.trade_date))
            self.assertTrue(valid.groupby("trade_date").size().eq(2).all())

    def test_recovery_requires_unique_exact_source(self):
        scores = pd.DataFrame({"url": ["a", "b", "c"], "title_raw": ["A", "B", "C"],
                               "ts": ["2026-12-10T09:00:00+08:00"] * 3, "symbol": ["1", "1", "2"]})
        observed = pd.DataFrame({"url": ["a", "b", "b", "c"], "title_raw": ["A", "B", "B", "different"],
                                 "ts": ["2026-12-11T12:00:00+08:00", "2026-12-11T13:00:00+08:00",
                                        "2026-12-11T14:00:00+08:00", "2026-12-11T15:00:00+08:00"]})
        verified, stats = recover_times(scores, observed)
        self.assertEqual(verified.url.tolist(), ["a"])
        self.assertEqual(stats["changed_timestamps"], 1)
        self.assertEqual(stats["unverified_rows"], 2)
