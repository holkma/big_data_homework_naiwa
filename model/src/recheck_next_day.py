"""用核实过时间的同批新闻重建面板，单独保存次日复核结果。"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from config import SENT_END, SENT_START
from src.features import build_panel, check_causality, check_no_leakage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="包含 raw 和 processed 的组内同批目录")
    parser.add_argument("verified", type=Path, help="已核实发布时间的打分新闻 Parquet")
    parser.add_argument("output", type=Path, help="新的复核结果目录")
    args = parser.parse_args()
    posts = pd.read_parquet(args.verified)
    if posts.empty:
        parser.error("核实后的新闻为空")
    bars = pd.read_parquet(args.batch / "processed/bars.parquet")
    comment = pd.read_parquet(args.batch / "processed/comment_panel.parquet")
    ann = pd.read_csv(args.batch / "raw/announcements_raw.csv", dtype={"symbol": str})
    panel = build_panel(posts, bars, comment, ann)
    if check_no_leakage(panel) + check_causality(bars, posts, comment, ann):
        raise SystemExit("复核面板未通过特征泄漏检查")
    args.output.mkdir(parents=True, exist_ok=False)
    target = args.output / "panel.parquet"
    panel.to_parquet(target, index=False)
    eligible = panel.dropna(subset=["sent_mean", "y_next"])
    window = panel[panel["trade_date"].between(SENT_START, SENT_END)]
    window_labeled = window.dropna(subset=["y_next"])
    stats = {
        "verified_news": len(posts),
        "panel_rows": len(panel),
        "news_stock_days": int(panel["sent_mean"].notna().sum()),
        "eligible_stock_days": len(eligible),
        "eligible_trading_days": int(eligible["trade_date"].nunique()),
        "eligible_symbols": int(eligible["symbol"].nunique()),
        "window_stock_days": len(window),
        "window_trading_days": int(window["trade_date"].nunique()),
        "window_covered_days": int(window.loc[window["sent_mean"].notna(), "trade_date"].nunique()),
        "window_labeled_stock_days": len(window_labeled),
    }
    (args.output / "panel_summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats), flush=True)
    for name, flags in (("sent_window", ["--sent-window"]), ("full_window", [])):
        subprocess.run(
            [sys.executable, "-m", "src.train", "--fast", "--panel", str(target),
             "--output-dir", str(args.output / name), *flags],
            check=True,
        )


if __name__ == "__main__":
    main()
