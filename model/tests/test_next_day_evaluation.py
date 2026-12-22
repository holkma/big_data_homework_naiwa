import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from src import news
from src.event_study import summarize_stock_days
from src.recover_news_times import apply_time_manifest, recover_times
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

    def test_manifest_checks_source_before_updating_selected_rows(self):
        original = pd.DataFrame({"symbol": ["000001", "600519"],
                                 "ts": ["2026-12-10T09:00:00+08:00"] * 2})
        corrected = pd.Timestamp("2026-12-11T14:05:00+08:00")
        with TemporaryDirectory() as workspace:
            scored = Path(workspace) / "scored.parquet"
            manifest = Path(workspace) / "times.json"
            original.to_parquet(scored, index=False)
            manifest.write_text(json.dumps({"source_sha256": hashlib.sha256(scored.read_bytes()).hexdigest(),
                                            "verified_rows": [[1, int(corrected.timestamp())]]}), encoding="utf-8")
            restored, stats = apply_time_manifest(scored, manifest)
            self.assertEqual(restored["symbol"].tolist(), ["600519"])
            self.assertEqual(restored["ts"].tolist(), [corrected])
            self.assertEqual(stats["unverified_rows"], 1)
            original.iloc[::-1].to_parquet(scored, index=False)
            with self.assertRaisesRegex(ValueError, "原始批次不一致"):
                apply_time_manifest(scored, manifest)

    def test_event_counts_same_direction_stock_and_date_once(self):
        events = pd.DataFrame({"event_dir": [-1, -1, -1, -1],
                               "symbol": ["000001", "000001", "000001", "600519"],
                               "event_date": pd.to_datetime(["2026-12-01", "2026-12-01", "2026-12-02", "2026-12-02"]),
                               "ex_1": [-0.03, -0.03, -0.02, 0.02]})
        result = summarize_stock_days(events, "ex_1")
        self.assertEqual(result.loc["利空", "样本数"], 3)
        self.assertAlmostEqual(result.loc["利空", "均值(%)"], -1.0)
