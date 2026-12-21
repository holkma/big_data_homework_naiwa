# -*- coding: utf-8 -*-
"""新浪财经 · 个股新闻抓取（四层文本里的「媒体层」，日频情绪主序列）。

结构（已实测）：容器是 div.datelist，每页约 40 条、全部来自同一天，
所以「一天一页」，翻到日期早于窗口起点就停。单只股票约 25 页、回溯 3–4 周。

用法（在 model/ 目录下）：
    python -m src.news 600519 --pages 2      # 试跑
    python -m src.news --all                 # 全股票池（60 只 × 约 25 页 ≈ 1 小时）
    python -m src.news --all --resume        # 断点续抓（默认就是续抓）

产物：
    data/raw/news_raw.parquet      列与 posts_raw 一致 + url / ts_guess
    data/raw/checkpoint_news.db
    data/raw/news_log.csv
"""

from __future__ import annotations

import argparse
import gzip
import io
import random
import re
import sqlite3
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd
from lxml import html as LH

from config import (
    DATA_RAW,
    MAX_PAGES_PER_STOCK,
    REQUEST_INTERVAL,
    SENT_END,
    SENT_START,
    SOURCE_NEWS,
    STOCK_POOL,
    TIMEOUT,
    TZ,
    UA,
    sina_prefix,
)

BASE = ("https://vip.stock.finance.sina.com.cn/corp/go.php/"
        "vCB_AllNewsStock/symbol/{prefix}{symbol}.phtml")
DB = DATA_RAW / "checkpoint_news.db"
OUT = DATA_RAW / "news_raw.parquet"
LOG = DATA_RAW / "news_log.csv"

DATE_TIME_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})(?:\s+(\d{2}):(\d{2}))?")
GB_CHARSET_RE = re.compile(rb"""charset\s*=\s*["']?gb(?:2312|k|18030)""", re.IGNORECASE)
DEFAULT_HOUR, DEFAULT_MIN = 9, 30      # 页面只给日期时，默认按开盘前发布


# ---------------------------------------------------------------- 基础设施
def init_db(path: Path = DB) -> sqlite3.Connection:
    con = sqlite3.connect(path)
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


def log_row(symbol, page, status, n_rows, cost, path: Path = LOG):
    pd.DataFrame(
        [{"ts": datetime.now().isoformat(timespec="seconds"), "symbol": symbol,
          "page": page, "status": status, "n_rows": n_rows, "cost_sec": round(cost, 2)}]
    ).to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8-sig")


def save_df(df: pd.DataFrame, path):
    try:
        df.to_parquet(path, index=False)
        print(f"已保存：{path}")
    except Exception as e:                       # noqa: BLE001
        alt = path.with_suffix(".csv")
        df.to_csv(alt, index=False, encoding="utf-8-sig")
        print(f"[warn] parquet 写入失败（{type(e).__name__}），已改存 {alt}")


def fetch(url: str, tries: int = 3) -> bytes | None:
    for i in range(tries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": UA,
                    "Accept-Language": "zh-CN,zh;q=0.9",
                    "Accept-Encoding": "gzip",
                    "Referer": "https://finance.sina.com.cn/",
                },
            )
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.GzipFile(fileobj=io.BytesIO(raw)).read()
                return raw
        except Exception as e:                   # noqa: BLE001
            print(f"    [warn] {type(e).__name__}: {e}")
            time.sleep(1.5 * (i + 1))
    return None


# ---------------------------------------------------------------- 解析
def parse_page(body: bytes, symbol: str, page: int) -> pd.DataFrame:
    """读取标题和与该链接相邻的发布时间。"""
    # 部分页面声明 GB2312，实际使用含扩展汉字的编码。
    html = body.decode("gb18030", errors="replace") if GB_CHARSET_RE.search(body[:5000]) else body
    doc = LH.fromstring(html)
    containers = doc.xpath('//div[@class="datelist"]')
    scope = containers[0] if containers else doc

    rows = []
    for a in scope.xpath(".//a"):
        title = " ".join(a.text_content().split())
        if len(title) < 8:
            continue
        href = a.get("href", "")
        parent = a.getparent()
        # 新浪的列表项可能共用同一个 ul，时间在各自链接前的文本中。
        previous = a.getprevious()
        prefix = parent.text if previous is None else previous.tail
        m = DATE_TIME_RE.search(prefix or "")
        if not m and len(parent.xpath(".//a")) == 1:
            m = DATE_TIME_RE.search(" ".join(parent.text_content().split()))
        if not m:
            continue

        y, mo, d, hh, mm = m.groups()
        guess = hh is None
        ts = pd.Timestamp(
            year=int(y), month=int(mo), day=int(d),
            hour=int(hh) if hh else DEFAULT_HOUR,
            minute=int(mm) if mm else DEFAULT_MIN,
            tz=TZ,
        )
        rows.append(
            {
                "source": SOURCE_NEWS,
                "symbol": symbol,
                "ts": ts,
                "title_raw": title,
                "author_hash": "",
                "read_cnt": -1,
                "comment_cnt": -1,
                "page": page,
                "crawl_ts": datetime.now(),
                "url": href if href.startswith("http") else "https:" + href,
                "ts_guess": bool(guess),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 主流程
def crawl_symbol(symbol: str, max_pages: int, con, log_path: Path = LOG,
                 html_dir: Path | None = None) -> pd.DataFrame:
    prefix = sina_prefix(symbol)
    win_start = pd.Timestamp(SENT_START, tz=TZ)
    win_end = pd.Timestamp(SENT_END, tz=TZ) + pd.Timedelta(days=1)
    frames = []

    for page in range(1, max_pages + 1):
        if page_done(con, symbol, page):
            continue

        url = BASE.format(prefix=prefix, symbol=symbol)
        if page > 1:
            url += f"?Page={page}"

        t0 = time.time()
        body = fetch(url)
        cost = time.time() - t0

        if body is None:
            mark(con, symbol, page, "fail", 0)
            log_row(symbol, page, "fail", 0, cost, log_path)
            print(f"  [{symbol}] p{page} 请求失败")
            time.sleep(random.uniform(*REQUEST_INTERVAL))
            continue

        if html_dir is not None:
            (html_dir / f"{symbol}_{page}.html").write_bytes(body)
        df = parse_page(body, symbol, page)
        newer_page = not df.empty and df["ts"].min() >= win_end
        if not df.empty:
            df = df[(df["ts"] >= win_start) & (df["ts"] < win_end)]

        mark(con, symbol, page, "ok", len(df))
        log_row(symbol, page, "ok", len(df), cost, log_path)
        shown = "-" if df.empty else str(df["ts"].min().date())
        print(f"  [{symbol}] p{page}: {len(df)} 条，最早 {shown}")

        if newer_page:
            time.sleep(random.uniform(*REQUEST_INTERVAL))
            continue
        if df.empty:
            print(f"  [{symbol}] 第 {page} 页无窗口内数据，停止")
            break

        frames.append(df)
        if df["ts"].min() <= win_start:
            print(f"  [{symbol}] 已回溯到窗口起点，停止")
            break

        time.sleep(random.uniform(*REQUEST_INTERVAL))

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def merge_save(new: pd.DataFrame, path: Path = OUT):
    if new.empty:
        print("\n没有新增数据")
        return
    if path.exists():
        old = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        allp = pd.concat([old, new], ignore_index=True)
    else:
        allp = new

    allp = allp.drop_duplicates(subset=["symbol", "title_raw", "ts"], keep="first")
    allp = allp.sort_values(["symbol", "ts"])
    save_df(allp, path)

    print(f"\n累计 {len(allp):,} 条，覆盖 {allp['symbol'].nunique()} 只股票")
    print(f"时间跨度 {allp['ts'].min()} ~ {allp['ts'].max()}")
    print(f"时间靠猜（页面只给日期）的比例：{allp['ts_guess'].mean():.1%}")
    print(allp.groupby("symbol").size().sort_values(ascending=False).head(10).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol", nargs="?", help="股票代码，如 600519")
    ap.add_argument("--all", action="store_true", help="抓整个股票池")
    ap.add_argument("--pages", type=int, default=MAX_PAGES_PER_STOCK, help="每只最多翻几页")
    ap.add_argument("--output-dir", type=Path, help="在独立批次目录中保存 HTML、新闻、日志和断点")
    args = ap.parse_args()

    symbols = list(STOCK_POOL) if args.all else [args.symbol]
    if not symbols or symbols == [None]:
        ap.error("要么给一个股票代码，要么加 --all")

    print(f"窗口 {SENT_START} ~ {SENT_END}，{len(symbols)} 只 × 最多 {args.pages} 页\n")
    output = args.output_dir or DATA_RAW
    output.mkdir(parents=True, exist_ok=True)
    html_dir = output / "pages" if args.output_dir else None
    if html_dir is not None:
        html_dir.mkdir(exist_ok=True)
    con = init_db(output / DB.name)
    total = pd.DataFrame()

    for sym in symbols:
        df = crawl_symbol(sym, args.pages, con, output / LOG.name, html_dir)
        if not df.empty:
            total = pd.concat([total, df], ignore_index=True)

    con.close()
    merge_save(total, output / OUT.name)


if __name__ == "__main__":
    main()
