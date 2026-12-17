# -*- coding: utf-8 -*-
"""股吧抓取：翻页 + 断点续抓 + 限速 + 日志。

用法（在 model/ 目录下）：
    python -m src.spider 600519 --pages 3        # 小批量试跑
    python -m src.spider --all --pages 80        # 全量（夜间跑，别在白天）
    python -m src.spider --all --resume          # 断点续抓（默认就是续抓）

产物：
    data/raw/posts_raw.parquet    列见总纲 4.2①，raw 只增不改
    data/raw/crawl_log.csv        每次请求一行
    data/raw/checkpoint.db        已抓页码，断点续抓靠它
"""

from __future__ import annotations

import argparse
import hashlib
import random
import re
import sqlite3
import time
from datetime import datetime

import pandas as pd
import requests
from lxml import html as LH

from config import (
    DATA_RAW,
    END_DATE,
    MAX_PAGES_PER_STOCK,
    MAX_RETRY,
    REQUEST_INTERVAL,
    START_DATE,
    STOCK_POOL,
    TIMEOUT,
    TZ,
    UA,
)

HEADERS = {
    "User-Agent": UA,
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Referer": "https://guba.eastmoney.com/",
}
TIME_RE = re.compile(r"(\d{2})-(\d{2})\s+(\d{2}):(\d{2})")
FULL_TIME_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})\s+(\d{2}):(\d{2})")
DB = DATA_RAW / "checkpoint.db"
LOG = DATA_RAW / "crawl_log.csv"
OUT = DATA_RAW / "posts_raw.parquet"


# ---------------------------------------------------------------- 基础设施
def init_db():
    con = sqlite3.connect(DB)
    con.execute(
        "CREATE TABLE IF NOT EXISTS pages("
        "symbol TEXT, page INTEGER, status TEXT, n_rows INTEGER, ts TEXT,"
        "PRIMARY KEY(symbol, page))"
    )
    con.commit()
    return con


def page_done(con, symbol: str, page: int) -> bool:
    cur = con.execute(
        "SELECT 1 FROM pages WHERE symbol=? AND page=? AND status='ok'", (symbol, page)
    )
    return cur.fetchone() is not None


def mark(con, symbol: str, page: int, status: str, n_rows: int):
    con.execute(
        "INSERT OR REPLACE INTO pages(symbol,page,status,n_rows,ts) VALUES(?,?,?,?,?)",
        (symbol, page, status, n_rows, datetime.now().isoformat(timespec="seconds")),
    )
    con.commit()


def log_row(symbol, page, status, n_rows, cost):
    row = pd.DataFrame(
        [
            {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "symbol": symbol,
                "page": page,
                "status": status,
                "n_rows": n_rows,
                "cost_sec": round(cost, 2),
            }
        ]
    )
    row.to_csv(LOG, mode="a", header=not LOG.exists(), index=False, encoding="utf-8-sig")


def sleep_polite():
    time.sleep(random.uniform(*REQUEST_INTERVAL))


def get(url: str):
    for i in range(MAX_RETRY):
        try:
            r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
            if r.status_code == 200 and r.content:
                return r
        except Exception:                       # noqa: BLE001
            pass
        time.sleep(1.5 * (i + 1))
    return None


# ---------------------------------------------------------------- 解析
def parse_time(raw: str) -> pd.Timestamp | None:
    """把「12-12 14:30」这类无年份时间补成完整时间。

    股吧列表页只给月日，年份靠推断：若月份晚于当前月份，视为上一年。
    """
    raw = (raw or "").strip()
    if not raw:
        return None
    now = datetime.now()

    m = FULL_TIME_RE.search(raw)
    if m:
        y, mo, d, hh, mm = map(int, m.groups())
        return pd.Timestamp(year=y, month=mo, day=d, hour=hh, minute=mm)

    m = TIME_RE.search(raw)
    if m:
        mo, d, hh, mm = map(int, m.groups())
        year = now.year if mo <= now.month else now.year - 1
        try:
            return pd.Timestamp(year=year, month=mo, day=d, hour=hh, minute=mm)
        except ValueError:
            return None
    return None


def author_hash(node) -> str:
    """只留哈希，不留昵称——合规要求。"""
    cand = node.xpath('.//a[contains(@class,"author")]')
    if not cand:
        anchors = [a for a in node.xpath(".//a") if a.text_content().strip()]
        cand = sorted(anchors, key=lambda a: len(a.text_content().strip()))[:1]
    if not cand:
        return ""
    name = cand[0].text_content().strip()
    return hashlib.md5(name.encode("utf-8")).hexdigest()[:8] if name else ""


def parse_page(content: bytes) -> list[dict]:
    doc = LH.fromstring(content)
    rows = doc.xpath('//div[contains(@class,"articleh")]')
    if not rows:
        rows = doc.xpath('//tr[contains(@class,"listitem")]')

    out = []
    for node in rows:
        txt = " ".join(node.text_content().split())
        anchors = [a.text_content().strip() for a in node.xpath(".//a") if a.text_content().strip()]
        if not anchors:
            continue
        title = max(anchors, key=len)
        nums = re.findall(r"\b(\d+)\b", txt)
        out.append(
            {
                "title_raw": title,
                "ts": parse_time(txt),
                "author_hash": author_hash(node),
                "read_cnt": int(nums[0]) if nums else -1,
                "comment_cnt": int(nums[1]) if len(nums) > 1 else -1,
            }
        )
    return out


# ---------------------------------------------------------------- 主流程
def crawl_one(symbol: str, max_pages: int, con) -> pd.DataFrame:
    frames = []
    prev_titles: set[str] = set()

    for page in range(1, max_pages + 1):
        if page_done(con, symbol, page):
            continue

        url = (
            f"https://guba.eastmoney.com/list,{symbol}.html"
            if page == 1
            else f"https://guba.eastmoney.com/list,{symbol},f_{page}.html"
        )
        t0 = time.time()
        resp = get(url)
        cost = time.time() - t0

        if resp is None:
            mark(con, symbol, page, "fail", 0)
            log_row(symbol, page, "fail", 0, cost)
            print(f"  [{symbol}] p{page} 请求失败，跳过")
            sleep_polite()
            continue

        rows = parse_page(resp.content)
        mark(con, symbol, page, "ok", len(rows))
        log_row(symbol, page, "ok", len(rows), cost)
        print(f"  [{symbol}] p{page}: {len(rows)} 行  ({cost:.1f}s)")

        if not rows:
            print(f"  [{symbol}] 第 {page} 页空，判定已到末页，停止翻页")
            break

        titles = {r["title_raw"] for r in rows}
        if titles and titles == prev_titles:
            print(f"  [{symbol}] 第 {page} 页与上页完全相同，停止（可能被限流）")
            break
        prev_titles = titles

        df = pd.DataFrame(rows)
        df["symbol"] = symbol
        df["page"] = page
        frames.append(df)
        sleep_polite()

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["ts"])
    df["crawl_ts"] = datetime.now()
    return df[
        ["symbol", "ts", "title_raw", "author_hash", "read_cnt", "comment_cnt", "page", "crawl_ts"]
    ]


def merge_save(new: pd.DataFrame):
    if new.empty:
        return
    if OUT.exists():
        old = pd.read_parquet(OUT)
        allp = pd.concat([old, new], ignore_index=True)
    else:
        allp = new
    allp = allp.drop_duplicates(subset=["symbol", "title_raw", "ts"], keep="first")
    allp["ts"] = pd.to_datetime(allp["ts"])
    if allp["ts"].dt.tz is None:
        allp["ts"] = allp["ts"].dt.tz_localize(TZ)
    else:
        allp["ts"] = allp["ts"].dt.tz_convert(TZ)
    allp = allp.sort_values(["symbol", "ts"])
    allp.to_parquet(OUT, index=False)
    print(f"\n累计 {len(allp):,} 条 -> {OUT}")
    print(allp.groupby("symbol").size().sort_values(ascending=False).head(10).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol", nargs="?", help="股票代码，如 600519")
    ap.add_argument("--all", action="store_true", help="抓整个股票池")
    ap.add_argument("--pages", type=int, default=3, help="每只股票最多翻几页")
    ap.add_argument("--resume", action="store_true", help="断点续抓（默认行为，无需指定）")
    args = ap.parse_args()

    symbols = list(STOCK_POOL) if args.all else [args.symbol]
    if not symbols or symbols == [None]:
        ap.error("要么给一个股票代码，要么加 --all")

    pages = min(args.pages, MAX_PAGES_PER_STOCK)
    con = init_db()
    total = pd.DataFrame()

    print(f"目标 {len(symbols)} 只 × 最多 {pages} 页；窗口 {START_DATE} ~ {END_DATE}\n")
    for sym in symbols:
        df = crawl_one(sym, pages, con)
        if not df.empty:
            total = pd.concat([total, df], ignore_index=True)

    con.close()
    merge_save(total)


if __name__ == "__main__":
    main()
