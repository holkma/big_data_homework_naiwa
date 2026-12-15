"""Download dated Eastmoney stock-comment indicators and record their coverage."""

import argparse
import json
import re
from time import sleep

import pandas as pd
import requests

from config import D2, TIME_ZONE
from src.storage import write_parquet


ENDPOINT = "https://datacenter-web.eastmoney.com/api/data/v1/get"
REPORTS = {
    "score_cm": ("RPT_STOCK_HISTORYMARK", "DIAGNOSE_DATE", "TOTAL_SCORE", 1),
    "attention": ("RPT_STOCK_MARKETFOCUS", "TRADE_DATE", "MARKET_FOCUS", 1),
    "inst_part": ("RPT_DMSK_TS_STOCKEVALUATE", "TRADE_DATE", "ORG_PARTICIPATE", 100),
}


def fetch_indicator(session, symbol, field):
    report, date_col, value_col, multiplier = REPORTS[field]
    response = session.get(ENDPOINT, params={
        "reportName": report, "filter": f'(SECURITY_CODE="{symbol}")',
        "columns": "ALL", "source": "WEB", "client": "WEB",
        "sortColumns": date_col, "sortTypes": "-1", "pageSize": 150, "pageNumber": 1,
    }, timeout=12)
    response.raise_for_status()
    result = response.json().get("result")
    if not result or not result.get("data"):
        raise ValueError(f"{report} returned no indicator history for {symbol}")
    data = pd.DataFrame(result["data"])
    if not data.SECURITY_CODE.eq(symbol).all():
        raise ValueError(f"{report} returned rows for an unexpected symbol")
    dates = pd.to_datetime(data[date_col], errors="raise").dt.normalize()
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError(f"{report} returned missing or duplicate dates")
    values = pd.to_numeric(data[value_col], errors="raise") * multiplier
    series = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(dates, name="trade_date"), name=field)
    summary = {"report": report, "source_field": value_col, "rows": len(series),
               "total_reported": int(result["count"]), "pages_reported": int(result["pages"]),
               "nonmissing": int(series.count()), "min_date": series.index.min().date().isoformat(),
               "max_date": series.index.max().date().isoformat()}
    return series, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]{6}", args.symbol):
        parser.error("--symbol must be a six-digit A-share code")
    directory = D2 / "public" / args.symbol
    directory.mkdir(parents=True, exist_ok=True)
    summary = {"symbol": args.symbol, "source": ENDPOINT, "reports": {}}
    series = []
    with requests.Session() as session:
        for field in REPORTS:
            if series:
                sleep(2)
            values, detail = fetch_indicator(session, args.symbol, field)
            series.append(values)
            summary["reports"][field] = detail
    frame = pd.concat(series, axis=1, sort=True).reset_index()
    frame.insert(0, "symbol", args.symbol)
    target = directory / "emotion_panel_sample.parquet"
    write_parquet(frame, target)
    summary["retrieved_at"] = pd.Timestamp.now(tz=TIME_ZONE).isoformat()
    summary["rows"] = len(frame)
    summary["complete_rows"] = int(frame[list(REPORTS)].notna().all(axis=1).sum())
    summary["missing_rate_on_union"] = frame[list(REPORTS)].isna().mean().to_dict()
    (directory / "emotion_source.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
