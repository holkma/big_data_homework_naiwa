"""D2 source probes; all output is kept separate from team production data."""

import argparse
import csv
from io import BytesIO
import json
from importlib.metadata import distribution
from time import monotonic

import pandas as pd
import requests

from config import ADJUST, D2, LABEL_SETS, PROBE_END, PROBE_START, PROBE_SYMBOL, TIME_ZONE
from src.spider import BASE, fetch_page
from src.storage import BARS_COLUMNS, POSTS, write_parquet


def read_labeled_samples(session):
    result = {}
    for name, repo in LABEL_SETS.items():
        files = {}
        for split in ("train", "test"):
            path = D2 / "labels" / name / f"{split}.csv"
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{split}.csv"
            if not path.is_file():
                response = session.get(url, timeout=15)
                response.raise_for_status()
                frame = pd.read_csv(BytesIO(response.content))
                if "label" not in frame or frame.empty:
                    raise ValueError(f"Unexpected structure in {repo}/{split}")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(response.content)
            frame = pd.read_csv(path)
            files[split] = {"rows": len(frame), "columns": list(frame),
                            "labels": {str(key): int(count) for key, count in frame.label.value_counts().items()}}
        result[name] = {"url": f"https://huggingface.co/datasets/{repo}", "files": files}
    return result


def read_posts(session):
    target = D2 / "posts_sample.parquet"
    if target.exists():
        previous = json.loads((D2 / "source_checks.json").read_text(encoding="utf-8")).get("posts", {})
        if previous.get("ok") and previous.get("rows") == len(pd.read_parquet(target)):
            return previous
        raise ValueError("Existing immutable sample has no matching source check")
    robots = session.get(f"{BASE}/robots.txt", timeout=10)
    if robots.status_code == 200:
        from urllib.robotparser import RobotFileParser
        rules = RobotFileParser()
        rules.parse(robots.text.splitlines())
        if not all(rules.can_fetch("*", f"{BASE}/list,{PROBE_SYMBOL}{suffix}.html") for suffix in ("", ",f_2")):
            raise PermissionError("robots.txt disallows the sample list pages")
    elif robots.status_code != 404:
        robots.raise_for_status()
    pages = []
    frames = []
    for page in (1, 2):
        started = monotonic()
        frame, url = fetch_page(session, PROBE_SYMBOL, page)
        pages.append({"page": page, "url": url, "rows": len(frame), "elapsed_s": round(monotonic() - started, 2),
                      "min_ts": str(frame.ts.min()), "max_ts": str(frame.ts.max())})
        frames.append(frame)
    if frames[0][["ts", "title_raw"]].equals(frames[1][["ts", "title_raw"]]):
        raise ValueError("Both list pages returned identical post rows")
    combined = pd.concat(frames, ignore_index=True)
    write_parquet(combined, target, schema=POSTS, immutable=True)
    with (D2 / "crawl_log.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pages[0]))
        writer.writeheader()
        writer.writerows(pages)
    return {"rows": len(combined), "robots_http": robots.status_code, "pages": pages,
            "missing": {name: round(float(combined[name].isna().mean()), 4) for name in combined},
            "count_missing": {name: round(float(combined[name].eq(-1).mean()), 4) for name in ("read_cnt", "comment_cnt")}}


def read_bars(_session):
    try:
        import akshare as ak
        frame = ak.stock_zh_a_hist_em(symbol=PROBE_SYMBOL, start_date=PROBE_START, end_date=PROBE_END,
                                     adjust=ADJUST, timeout=12)
        if frame.empty:
            raise ValueError("No price bars returned by AKShare")
    except (ImportError, OSError, requests.RequestException, ValueError) as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}
    frame = frame.rename(columns={"日期": "trade_date", "开盘": "open", "最高": "high", "最低": "low", "收盘": "close",
                                  "成交量": "volume", "成交额": "amount", "换手率": "turnover", "涨跌幅": "pct_chg"})
    source = f"AKShare {ak.__version__} stock_zh_a_hist_em"
    frame = frame.assign(symbol=PROBE_SYMBOL)[BARS_COLUMNS]
    for name in BARS_COLUMNS[2:]:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    frame["trade_date"] = pd.to_datetime(frame.trade_date)
    frame = frame.sort_values("trade_date").reset_index(drop=True)
    write_parquet(frame, D2 / "bars_sample.parquet")
    return {"rows": len(frame), "columns": list(frame), "adjust": ADJUST, "source": source,
            "min_date": str(frame.trade_date.min().date()), "max_date": str(frame.trade_date.max().date())}


def read_backup_bars(session):
    endpoint = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
    start, end = (pd.Timestamp(value).date().isoformat() for value in (PROBE_START, PROBE_END))
    board = f"sh{PROBE_SYMBOL}"
    response = session.get(endpoint, params={"param": f"{board},day,{start},{end},50,qfq"}, timeout=12)
    response.raise_for_status()
    result = response.json()
    if result["code"] != 0:
        raise ValueError("Tencent quote API returned an error")
    rows = result["data"][board]["qfqday"]
    columns = ["trade_date", "open", "close", "high", "low", "volume"]
    frame = pd.DataFrame([row[:len(columns)] for row in rows], columns=columns)
    if frame.empty:
        raise ValueError("No adjusted bars returned by Tencent")
    numeric_columns = [column for column in columns[1:]]
    frame[numeric_columns] = frame[numeric_columns].apply(pd.to_numeric, errors="raise")
    frame["trade_date"] = pd.to_datetime(frame.trade_date, format="%Y-%m-%d")
    frame.insert(0, "symbol", PROBE_SYMBOL)
    frame = frame.sort_values("trade_date").reset_index(drop=True)
    if frame.trade_date.duplicated().any() or not frame.trade_date.between(start, end).all():
        raise ValueError("Unexpected dates in Tencent sample")
    write_parquet(frame, D2 / "bars_backup_sample.parquet")
    return {"rows": len(frame), "columns": list(frame), "adjust": ADJUST, "source": "腾讯财经",
            "url": response.url, "min_date": str(frame.trade_date.min().date()),
            "max_date": str(frame.trade_date.max().date())}


def read_calendar(_session):
    try:
        import akshare as ak
    except ImportError:
        package = distribution("akshare")
        calendar = package.locate_file("akshare/data/calendar.json")
        dates = pd.DataFrame({"trade_date": pd.to_datetime(json.loads(calendar.read_text()), format="%Y%m%d")})
        source = f"AKShare {package.version} 随包交易日历"
    else:
        dates = ak.calendar_trade_date_hist_sina()
        dates["trade_date"] = pd.to_datetime(dates.trade_date)
        source = f"AKShare {ak.__version__} calendar_trade_date_hist_sina"
    dates = dates.sort_values("trade_date").drop_duplicates()
    write_parquet(dates, D2 / "trade_calendar.parquet")
    return {"rows": len(dates), "max_date": str(dates.trade_date.max().date()), "source": source}


SOURCES = {"labels": read_labeled_samples, "posts": read_posts, "bars": read_bars,
           "bars_backup": read_backup_bars, "calendar": read_calendar}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="*")
    args = parser.parse_args()
    if any(source not in SOURCES for source in args.sources):
        parser.error("sources: " + ", ".join(SOURCES))
    D2.mkdir(parents=True, exist_ok=True)
    path = D2 / "source_checks.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    failures = False
    with requests.Session() as session:
        session.headers["User-Agent"] = "Mozilla/5.0 (compatible; coursework data sample)"
        for name in args.sources or SOURCES:
            try:
                details = {"ok": True, **SOURCES[name](session)}
            except (ImportError, ValueError, OSError, KeyError, requests.RequestException) as error:
                details = {"ok": False, "error": f"{type(error).__name__}: {error}"}
                failures = True
            failures |= not details["ok"]
            details.setdefault("checked_at", pd.Timestamp.now(tz=TIME_ZONE).isoformat())
            previous[name] = details
            path.write_text(json.dumps(previous, ensure_ascii=False, indent=2), encoding="utf-8")
            print(name, json.dumps(details, ensure_ascii=False), flush=True)
    return int(failures)


if __name__ == "__main__":
    raise SystemExit(main())
