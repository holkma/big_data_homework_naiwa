"""Measure coverage on an explicit stock-by-trading-day grid."""

from pathlib import Path
import argparse
import json

import pandas as pd

from config import D2
from src.timeutil import assign_trade_date_vec


def measure(posts, calendar, symbols, start, end):
    days = pd.DatetimeIndex(calendar).normalize().sort_values().unique()
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if days.empty or start < days[0] or end > days[-1]:
        raise ValueError("The calendar does not span the requested trading window")
    window = days[(days >= start) & (days <= end)]
    if not symbols or window.empty:
        raise ValueError("The stock pool and target trading window must be nonempty")
    eligible = posts.loc[posts.symbol.isin(symbols)].copy()
    eligible["trade_date"] = assign_trade_date_vec(eligible.ts, days)
    if eligible.trade_date.isna().any():
        raise ValueError("Extend the calendar before measuring coverage")
    eligible = eligible.loc[eligible.trade_date.isin(window)]
    counts = eligible.groupby(["symbol", "trade_date"]).size()
    grid = pd.MultiIndex.from_product([symbols, window], names=["symbol", "trade_date"])
    missing = counts.reindex(grid, fill_value=0).eq(0)
    return {
        "raw_posts_assigned_to_window": len(eligible),
        "trading_days": len(window),
        "covered_trading_days": eligible.trade_date.nunique(),
        "trading_day_coverage": eligible.trade_date.nunique() / len(window),
        "stock_days": len(grid),
        "missing_stock_days": int(missing.sum()),
        "is_missing_rate": float(missing.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_dir", type=Path, help="Directory produced by src.spider")
    parser.add_argument("--calendar", type=Path, default=D2 / "trade_calendar.parquet")
    parser.add_argument("--start", help="First target trading day, defaults to batch start")
    parser.add_argument("--end", help="Last target trading day, defaults to batch end")
    args = parser.parse_args()
    settings = json.loads((args.batch_dir / "batch.json").read_text(encoding="utf-8"))
    pages = sorted(args.batch_dir.glob("*/page-*.parquet"))
    if not pages:
        parser.error("No saved pages found")
    posts = pd.concat([pd.read_parquet(path, columns=["symbol", "ts"]) for path in pages], ignore_index=True)
    calendar = pd.read_parquet(args.calendar).trade_date
    start, end = args.start or settings["start"], args.end or settings["end"]
    print(json.dumps(measure(posts, calendar, settings["symbols"], start, end), indent=2))


if __name__ == "__main__":
    main()
