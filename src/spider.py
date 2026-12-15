"""Read the embedded dataset on public Eastmoney list pages."""

import argparse
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import json
import re
import sqlite3
from time import monotonic, sleep
from random import uniform
from urllib.robotparser import RobotFileParser

import pandas as pd
import requests

from config import END_DATE, RAW, START_DATE, STOCK_POOL, TIME_ZONE
from src.storage import POSTS, write_parquet

BASE = "https://guba.eastmoney.com"
ARTICLE_LIST = re.compile(r"\bvar\s+article_list\s*=\s*")


def parse_listing(page_html: str, symbol: str, page: int, crawled_at: datetime) -> pd.DataFrame:
    match = ARTICLE_LIST.search(page_html)
    if not match:
        raise ValueError("The list page did not return article_list")
    listing = json.JSONDecoder().raw_decode(page_html[match.end():])[0]
    if listing.get("bar_code") != symbol or not isinstance(listing.get("re"), list):
        raise ValueError("The list did not match the requested symbol")

    def count(value):
        return int(value) if type(value) is int and value >= 0 else -1

    rows = []
    for post in listing["re"]:
        title, stamp = post.get("post_title"), post.get("post_publish_time")
        if not isinstance(title, str) or not title.strip() or not isinstance(stamp, str):
            continue
        published = pd.Timestamp(datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S")).tz_localize(TIME_ZONE)
        author = post.get("user_id")
        rows.append({"symbol": symbol, "ts": published, "title_raw": title,
                     "author_hash": sha256(str(author).encode()).hexdigest()[:8] if author else None,
                     "read_cnt": count(post.get("post_click_count")), "comment_cnt": count(post.get("post_comment_count")),
                     "page": page, "crawl_ts": crawled_at})
    if not rows:
        raise ValueError("No post with a usable publication timestamp was returned")
    return pd.DataFrame(rows, columns=POSTS.names)


def list_url(symbol: str, page: int) -> str:
    if not re.fullmatch(r"[0-9]{6}", symbol) or not 1 <= page <= 32767:
        raise ValueError("Symbol must be six digits and page must fit int16")
    suffix = "" if page == 1 else f",f_{page}"
    return f"{BASE}/list,{symbol}{suffix}.html"


def fetch_page(session: requests.Session, symbol: str, page: int) -> tuple[pd.DataFrame, str]:
    url = list_url(symbol, page)
    sleep(uniform(2.0, 2.5))
    response = session.get(url, timeout=12)
    response.raise_for_status()
    return parse_listing(response.text, symbol, page, pd.Timestamp.now(tz=TIME_ZONE)), url


def robot_rules(session):
    response = session.get(f"{BASE}/robots.txt", timeout=12)
    rules = RobotFileParser()
    if response.status_code == 404:
        rules.parse([])
    else:
        response.raise_for_status()
        rules.parse(response.text.splitlines())
    return rules


def capture_page(session, db, path, symbol, page, start, stop):
    if path.is_file():
        return
    for attempt in range(1, 4):
        started = monotonic()
        rows = 0
        failure = None
        try:
            frame, _ = fetch_page(session, symbol, page)
            frame = frame.loc[frame.ts.ge(start) & frame.ts.lt(stop)].reset_index(drop=True)
            write_parquet(frame, path, schema=POSTS, immutable=True)
            rows = len(frame)
            status = "ok"
        except requests.HTTPError as exc:
            code = exc.response.status_code
            status = "rate_limited" if code == 429 else f"http_{code}"
            failure = exc
            retry = 500 <= code <= 599
        except (requests.ConnectionError, requests.Timeout) as exc:
            status, failure, retry = type(exc).__name__, exc, True
        except (ValueError, OSError) as exc:
            status, failure, retry = type(exc).__name__, exc, False
        with db:
            db.execute("INSERT INTO attempts VALUES (?, ?, ?, ?, ?, ?, ?)", (
                pd.Timestamp.now(tz=TIME_ZONE).isoformat(), symbol, page, attempt,
                status, round(monotonic() - started, 3), rows))
        if failure is None:
            return
        if not retry or attempt == 3:
            raise failure
        sleep(2 ** attempt)


def run_batch(session, directory, symbols, start, end, last_page):
    """Append page files and a request log. An atomic page file is the checkpoint."""
    start_stamp = pd.Timestamp(start).tz_localize(TIME_ZONE)
    stop_stamp = pd.Timestamp(end + timedelta(days=1)).tz_localize(TIME_ZONE)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "batch.json"
    settings = {"symbols": list(symbols), "start": start.isoformat(), "end": end.isoformat()}
    try:
        with manifest.open("x", encoding="utf-8") as handle:
            json.dump(settings, handle, indent=2)
    except FileExistsError:
        if json.loads(manifest.read_text(encoding="utf-8")) != settings:
            raise ValueError("Batch dates and stock pool cannot change on resume")
    db = sqlite3.connect(directory / "crawl.sqlite3")
    try:
        db.execute("""CREATE TABLE IF NOT EXISTS attempts (
            at TEXT, symbol TEXT, page INTEGER, attempt INTEGER, status TEXT, elapsed_s REAL, rows INTEGER
        )""")
        rules = None
        for symbol in symbols:
            for page in range(1, last_page + 1):
                path = directory / symbol / f"page-{page:05d}.parquet"
                if path.is_file():
                    continue
                if rules is None:
                    rules = robot_rules(session)
                if not rules.can_fetch("*", list_url(symbol, page)):
                    raise PermissionError(f"robots.txt disallows {symbol} page {page}")
                capture_page(session, db, path, symbol, page, start_stamp, stop_stamp)
    finally:
        cursor = db.execute("SELECT * FROM attempts ORDER BY rowid")
        with (directory / "crawl_log.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow([column[0] for column in cursor.description])
            writer.writerows(cursor)
        db.close()


def main():
    parser = argparse.ArgumentParser(description="Collect a bounded batch of public Eastmoney list pages.")
    parser.add_argument("--batch", required=True, help="Unique dataset version or pilot name")
    parser.add_argument("--symbols", nargs="+", default=STOCK_POOL)
    parser.add_argument("--start", default=START_DATE, help="Inclusive publication day, YYYY-MM-DD")
    parser.add_argument("--end", default=END_DATE, help="Inclusive publication day, YYYY-MM-DD")
    parser.add_argument("--pages", type=int, required=True, help="Maximum page number per symbol")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.batch):
        parser.error("--batch accepts only ASCII letters, digits, underscores and hyphens")
    if not args.symbols or any(not re.fullmatch(r"[0-9]{6}", symbol) for symbol in args.symbols):
        parser.error("An explicit six-digit stock pool is required")
    if len(set(args.symbols)) != len(args.symbols) or not 1 <= args.pages <= 32767:
        parser.error("Use unique symbols and at most 32767 pages per symbol")
    try:
        start, end = (datetime.strptime(value, "%Y-%m-%d").date() for value in (args.start, args.end))
    except (ValueError, TypeError):
        parser.error("Provide a start and end publication date as YYYY-MM-DD")
    if start > end:
        parser.error("Start must precede or equal end")
    with requests.Session() as session:
        session.headers["User-Agent"] = "Mozilla/5.0 (compatible; coursework data sample)"
        run_batch(session, RAW / args.batch, args.symbols, start, end, args.pages)


if __name__ == "__main__":
    main()
