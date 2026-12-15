"""Create a date-bounded Tencent qfq daily price sample in the team bar schema."""

import argparse
import json
import re

import pandas as pd
import requests

from config import D2, TIME_ZONE
from src.storage import BARS_COLUMNS, write_parquet


ENDPOINT = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"


def fetch_bars(session, symbol, start, end):
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if not re.fullmatch(r"(?:sh|sz)[0-9]{6}", symbol):
        raise ValueError("Use a market-prefixed code such as sh600519")
    if not pd.Timedelta(0) <= end - start <= pd.Timedelta(days=366):
        raise ValueError("Choose a valid date window of at most 366 days")
    since = (start - pd.Timedelta(days=30)).date().isoformat()
    until = end.date().isoformat()
    response = session.get(ENDPOINT, params={
        "_var": "kline_dayqfq", "param": f"{symbol},day,{since},{until},400,qfq",
    }, timeout=15)
    response.raise_for_status()
    match = re.fullmatch(r"\s*kline_dayqfq\s*=\s*(\{.*\})\s*;?\s*", response.text, re.DOTALL)
    payload = json.loads(match[1]) if match else response.json()
    quotes = payload["data"][symbol]["qfqday"]
    values = [[row[i] for i in (0, 1, 2, 3, 4, 5, 7, 8)] for row in quotes]
    names = ["trade_date", "open", "close", "high", "low", "volume", "turnover", "amount"]
    frame = pd.DataFrame(values, columns=names)
    frame["trade_date"] = pd.to_datetime(frame.trade_date, format="%Y-%m-%d", errors="raise")
    frame[names[1:]] = frame[names[1:]].apply(pd.to_numeric, errors="raise")
    if frame.trade_date.duplicated().any() or frame.trade_date.isna().any():
        raise ValueError("Tencent returned missing or duplicate dates")
    frame = frame.sort_values("trade_date").loc[frame.volume.gt(0)].copy()
    if not frame.low.le(frame[["open", "close", "high"]].min(axis=1)).all() or not frame.high.ge(
            frame[["open", "close"]].max(axis=1)).all():
        raise ValueError("Tencent returned inconsistent daily prices")
    frame["volume"] *= 100  # Tencent SH/SZ A-share hands to shares.
    frame["amount"] *= 10000  # Ten thousand CNY to CNY.
    frame["pct_chg"] = frame.close.pct_change(fill_method=None) * 100
    frame["pct_chg"] = frame.pct_chg.where(frame.pct_chg.abs().lt(float("inf")))
    frame["symbol"] = symbol[2:]
    frame = frame.loc[frame.trade_date.between(start, end), BARS_COLUMNS].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No qfq data in requested interval")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    with requests.Session() as session:
        frame = fetch_bars(session, args.symbol, args.start, args.end)
    directory = D2 / "public" / args.symbol[2:]
    target = directory / "bars_qfq_public_sample.parquet"
    write_parquet(frame, target)
    metadata = {
        "symbol": args.symbol, "provider": "Tencent Finance", "endpoint": ENDPOINT, "adjust": "qfq",
        "requested_start": args.start, "requested_end": args.end,
        "first_date": frame.trade_date.min().date().isoformat(),
        "last_date": frame.trade_date.max().date().isoformat(), "rows": len(frame),
        "retrieved_at": pd.Timestamp.now(tz=TIME_ZONE).isoformat(),
        "volume_unit": "shares", "amount_unit": "CNY", "turnover_unit": "percentage points",
        "pct_chg": "100 * percentage change of adjusted closes; includes lookback when available",
        "missing_rates": frame.isna().mean().to_dict(),
    }
    (directory / "bars_source.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
