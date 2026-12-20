# -*- coding: utf-8 -*-
"""巨潮资讯 · 上市公司公告抓取（四层文本里的「事件层」，长历史主力）。

用法（在 model/ 目录下）：
    python -m src.announce 600519 --pages 2      # 试跑：1 只股票 2 页
    python -m src.announce --all                 # 全股票池（约 25 页/股，1 小时内）
    python -m src.announce --all --tag           # 抓完顺便打事件标签

产物：
    data/raw/announcements_raw.parquet   原始公告（统一成 posts_raw 的列 + 公告专有列）
    data/raw/announcements_events.parquet 事件标签宽表（good_*/bad_* 哑变量）
    data/raw/checkpoint_ann.db           断点续抓

只用标准库 urllib（不依赖 requests），接口返回 JSON。
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from datetime import datetime

import pandas as pd

from config import (
    ANN_EVENT_KEYWORDS,
    DATA_RAW,
    END_DATE,
    REQUEST_INTERVAL,
    SOURCE_ANN,
    START_DATE,
    STOCK_POOL,
    TIMEOUT,
    TZ,
    UA,
)

BASE_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
STATIC_PREFIX = "http://static.cninfo.com.cn/"
REFERER = "http://www.cninfo.com.cn/new/commonUrl?url=disclosure/list/notice"
DB = DATA_RAW / "checkpoint_ann.db"
OUT = DATA_RAW / "announcements_raw.parquet"
OUT_EVENTS = DATA_RAW / "announcements_events.parquet"
LOG = DATA_RAW / "announce_log.csv"
TAG_RE = re.compile(r"<[^>]+>")


# ---------------------------------------------------------------- 基础设施
def init_db() -> sqlite3.Connection:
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
    pd.DataFrame(
        [{"ts": datetime.now().isoformat(timespec="seconds"), "symbol": symbol,
          "page": page, "status": status, "n_rows": n_rows, "cost_sec": round(cost, 2)}]
    ).to_csv(LOG, mode="a", header=not LOG.exists(), index=False, encoding="utf-8-sig")


def save_df(df: pd.DataFrame, path):
    """优先 parquet；没装 pyarrow 就退回 csv，别让整个流程挂掉。"""
    try:
        df.to_parquet(path, index=False)
        print(f"已保存：{path}")
    except Exception as e:                       # noqa: BLE001
        alt = path.with_suffix(".csv")
        df.to_csv(alt, index=False, encoding="utf-8-sig")
        print(f"[warn] parquet 写入失败（{type(e).__name__}），已改存 {alt}")
        print("       建议：pip install pyarrow")


def post_json(data: dict, tries: int = 3) -> dict | None:
    body = urllib.parse.urlencode(data).encode()
    for i in range(tries):
        try:
            req = urllib.request.Request(
                BASE_URL,
                data=body,
                headers={
                    "User-Agent": UA,
                    "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
                    "Accept": "application/json, text/javascript, */*; q=0.01",
                    "X-Requested-With": "XMLHttpRequest",
                    "Referer": REFERER,
                },
            )
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                return json.loads(r.read().decode("utf-8", "ignore"))
        except Exception as e:                   # noqa: BLE001
            print(f"    [warn] {type(e).__name__}: {e}")
            time.sleep(1.5 * (i + 1))
    return None


# ---------------------------------------------------------------- 抓取
def fetch_page(symbol: str, page: int, page_size: int = 30) -> dict | None:
    return post_json(
        {
            "pageNum": page,
            "pageSize": page_size,
            "column": "szse",
            "tabName": "fulltext",
            "plate": "",
            "stock": "",
            "searchkey": symbol,
            "secDate": f"{START_DATE}~{END_DATE}",
            "seDate": f"{START_DATE}~{END_DATE}",
            "category": "",
            "trade": "",
            "sortName": "",
            "sortType": "",
            "isHLtitle": "false",          # 关掉高亮，省得再剥 <em>
        }
    )


def parse_items(items: list[dict], symbol: str, page: int) -> pd.DataFrame:
    rows = []
    for it in items:
        title = TAG_RE.sub("", str(it.get("announcementTitle", ""))).strip()
        ms = it.get("announcementTime")
        ts = pd.NaT
        if isinstance(ms, (int, float)) and ms > 0:
            ts = pd.to_datetime(ms, unit="ms", utc=True).tz_convert(TZ)
        adj = it.get("adjunctUrl") or ""
        rows.append(
            {
                "source": SOURCE_ANN,
                "symbol": symbol,
                "ts": ts,
                "title_raw": title,
                "author_hash": "",                       # 公告无作者
                "read_cnt": -1,
                "comment_cnt": -1,
                "page": page,
                "crawl_ts": datetime.now(),
                "ann_id": it.get("announcementId", ""),
                "ann_type": it.get("announcementTypeName") or "",
                "sec_name": TAG_RE.sub("", str(it.get("secName", ""))),
                "url": (STATIC_PREFIX + adj) if adj else "",
            }
        )
    return pd.DataFrame(rows)


def crawl_symbol(symbol: str, max_pages: int, con) -> pd.DataFrame:
    frames = []
    win_start = pd.Timestamp(START_DATE, tz=TZ)
    win_end = pd.Timestamp(END_DATE, tz=TZ) + pd.Timedelta(days=1)

    for page in range(1, max_pages + 1):
        if page_done(con, symbol, page):
            continue

        t0 = time.time()
        obj = fetch_page(symbol, page)
        cost = time.time() - t0

        if obj is None:
            mark(con, symbol, page, "fail", 0)
            log_row(symbol, page, "fail", 0, cost)
            print(f"  [{symbol}] p{page} 请求失败")
            time.sleep(random.uniform(*REQUEST_INTERVAL))
            continue

        items = obj.get("announcements") or []
        total = obj.get("totalRecordNum")
        df = parse_items(items, symbol, page)

        if not df.empty:
            df = df[(df["ts"] >= win_start) & (df["ts"] < win_end)]

        mark(con, symbol, page, "ok", len(df))
        log_row(symbol, page, "ok", len(df), cost)
        print(f"  [{symbol}] p{page}: 返回 {len(items)} 条，窗口内 {len(df)} 条"
              f"（totalRecordNum={total}）")

        if df.empty:
            print(f"  [{symbol}] 第 {page} 页无窗口内数据，停止")
            break

        frames.append(df)
        oldest = df["ts"].min()
        if oldest <= win_start:
            print(f"  [{symbol}] 已回溯到 {oldest.date()}，早于窗口起点，停止")
            break

        time.sleep(random.uniform(*REQUEST_INTERVAL))

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def merge_save(new: pd.DataFrame):
    if new.empty:
        print("\n没有新增数据")
        return
    if OUT.exists():
        old = pd.read_parquet(OUT) if OUT.suffix == ".parquet" else pd.read_csv(OUT)
        allp = pd.concat([old, new], ignore_index=True)
    else:
        allp = new

    allp = allp.drop_duplicates(subset=["symbol", "title_raw", "ts"], keep="first")
    allp = allp.sort_values(["symbol", "ts"])
    save_df(allp, OUT)

    print(f"\n累计 {len(allp):,} 条，覆盖 {allp['symbol'].nunique()} 只股票")
    span = allp.groupby("symbol")["ts"].agg(["min", "max", "count"])
    print(span.head(10).to_string())


# ---------------------------------------------------------------- 公司名核对（防 searchkey 模糊匹配混入别家公告）
# 巨潮 searchkey 是模糊搜索：查 "000001" 会返回海光信息、浩瀚深度等别家公司的公告。
# 用返回的 sec_name 与股票池名称核对，只保留本公司的公告。
NAME_ALIASES = {
    "豪威集团": "韦尔股份",      # 603501 已更名（公告标题里同时出现“韦尔转债/豪威集成电路”）
}


def _norm_name(s) -> str:
    import re
    import unicodedata

    s = unicodedata.normalize("NFKC", str(s or ""))
    return re.sub(r"\s+", "", s)


def filter_matched(ann: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """只保留 sec_name 与 STOCK_POOL[symbol] 匹配的公告。

    NFKC 解决 京东方Ａ→京东方A；去空白解决 五 粮 液→五粮液；
    NAME_ALIASES 处理更名。其他对不上的一律剔除（它们属于别的公司）。
    """
    if ann is None or ann.empty or "sec_name" not in ann.columns:
        return ann
    a = ann.copy()
    a["symbol"] = a["symbol"].astype(str).str.strip().str.zfill(6)
    want = a["symbol"].map(STOCK_POOL).map(_norm_name)
    got = a["sec_name"].map(_norm_name).replace(NAME_ALIASES)
    keep = got.eq(want)
    if verbose:
        print(f"公告公司名核对：{len(a):,} 条中匹配 {int(keep.sum()):,} 条，"
              f"剔除错配 {int((~keep).sum()):,} 条（{1 - keep.mean():.1%}）")
    return a[keep].reset_index(drop=True)


# ---------------------------------------------------------------- 事件标签
def tag_events(df: pd.DataFrame) -> pd.DataFrame:
    """公告是模板化文书，用事件词典判方向，比情感模型可靠、可解释。"""
    out = df.copy()
    title = out["title_raw"].fillna("")

    for direction, groups in ANN_EVENT_KEYWORDS.items():
        for name, kws in groups.items():
            col = f"{'good' if direction == 'good' else 'bad'}_{name}"
            out[col] = title.apply(lambda t, k=kws: int(any(w in t for w in k)))

    good_cols = [c for c in out.columns if c.startswith("good_")]
    bad_cols = [c for c in out.columns if c.startswith("bad_")]
    out["event_dir"] = (out[good_cols].sum(axis=1) > 0).astype(int) - \
                       (out[bad_cols].sum(axis=1) > 0).astype(int)
    out["is_event"] = ((out[good_cols].sum(axis=1) + out[bad_cols].sum(axis=1)) > 0).astype(int)

    print("\n事件分布：")
    print(f"  利好类 {int((out['event_dir'] > 0).sum()):,} 条")
    print(f"  利空类 {int((out['event_dir'] < 0).sum()):,} 条")
    print(f"  中性   {int((out['event_dir'] == 0).sum()):,} 条")
    print(f"  命中事件词典的比例：{out['is_event'].mean():.1%}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol", nargs="?", help="股票代码，如 600519")
    ap.add_argument("--all", action="store_true", help="抓整个股票池")
    ap.add_argument("--pages", type=int, default=30, help="每只股票最多翻几页")
    ap.add_argument("--tag", action="store_true", help="抓完打事件标签")
    args = ap.parse_args()

    symbols = list(STOCK_POOL) if args.all else [args.symbol]
    if not symbols or symbols == [None]:
        ap.error("要么给一个股票代码，要么加 --all")

    print(f"窗口 {START_DATE} ~ {END_DATE}，{len(symbols)} 只 × 最多 {args.pages} 页\n")
    con = init_db()
    total = pd.DataFrame()

    for sym in symbols:
        df = crawl_symbol(sym, args.pages, con)
        if not df.empty:
            total = pd.concat([total, df], ignore_index=True)

    con.close()
    merge_save(total)

    if args.tag and OUT.exists():
        base = pd.read_parquet(OUT) if OUT.suffix == ".parquet" else pd.read_csv(OUT)
        tagged = tag_events(base)
        save_df(tagged, OUT_EVENTS)


if __name__ == "__main__":
    main()
