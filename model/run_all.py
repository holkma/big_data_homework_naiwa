# -*- coding: utf-8 -*-
"""一键跑完数据层：公告（8 个月）→ 新闻（4 周）→ 行情与情绪代理。

用法（在 model/ 目录下）：
    python run_all.py --quick      # 每只 2 页，10 分钟内验通管线（推荐先跑这个）
    python run_all.py              # 全量，约 1.5 小时（建议夜间）
    python run_all.py --skip-market  # 只抓文本，行情稍后再补

跑完会打印一张「数据体检表」，这张表直接可以贴进报告 5.1。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime

import pandas as pd

from config import DATA_PROC, DATA_RAW, EVENT_END, EVENT_START, SENT_END, SENT_START


def run(module: str, extra: list[str]) -> bool:
    cmd = [sys.executable, "-m", module] + extra
    print(f"\n{'='*68}\n$ {' '.join(cmd[1:])}\n{'='*68}")
    t0 = time.time()
    code = subprocess.call(cmd)
    print(f"→ 退出码 {code}，用时 {time.time()-t0:.0f}s")
    if code != 0:
        print(f"   ⚠️  {module} 失败了，单独跑一遍看完整报错：")
        print(f"      {sys.executable} -m {module} "
              + ("--check" if module == "src.market" else " ".join(extra)))
    return code == 0


def load(name: str) -> pd.DataFrame | None:
    for suffix in (".parquet", ".csv"):
        p = DATA_RAW / f"{name}{suffix}" if suffix == ".csv" else DATA_PROC / f"{name}{suffix}"
        if p.exists():
            return pd.read_parquet(p) if suffix == ".parquet" else pd.read_csv(p)
    return None


def health_check():
    print(f"\n{'='*68}\n数据体检表\n{'='*68}")

    rows = []
    targets = [
        ("公告", DATA_RAW / "announcements_raw", "EVENT"),
        ("新闻", DATA_RAW / "news_raw", "SENT"),
        ("行情", DATA_PROC / "bars", "EVENT"),
        ("情绪代理", DATA_PROC / "comment_panel", "EVENT"),
    ]
    for label, stem, win in targets:
        df = None
        for ext in (".parquet", ".csv"):
            p = stem.with_suffix(ext)
            if p.exists():
                df = pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
                break
        if df is None or df.empty:
            rows.append([label, "—", "—", "—", "缺失"])
            continue
        ts = pd.to_datetime(df["ts"]) if "ts" in df else pd.to_datetime(df["trade_date"])
        rows.append([
            label,
            f"{len(df):,}",
            f"{df['symbol'].nunique()}" if "symbol" in df else "—",
            f"{ts.min().date()} ~ {ts.max().date()}",
            "OK",
        ])

    print(pd.DataFrame(rows, columns=["数据", "行数", "股票数", "时间跨度", "状态"])
          .to_string(index=False))

    print(f"\n窗口设定：事件 {EVENT_START}~{EVENT_END}（8 个月）"
          f"｜情绪 {SENT_START}~{SENT_END}（4 周）")
    print("判据（D5）：帖子/新闻总量 ≥ 5 万、覆盖日 ≥ 80%、缺失 ≤ 10%")
    print(f"生成时间：{datetime.now():%Y-%m-%d %H:%M}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="每只 2 页，快速验通")
    ap.add_argument("--skip-market", action="store_true")
    ap.add_argument("--skip-announce", action="store_true")
    ap.add_argument("--skip-news", action="store_true")
    args = ap.parse_args()

    pages = ["--pages", "2"] if args.quick else []

    if not args.skip_announce:
        run("src.announce", ["--all", "--tag"] + pages)
    if not args.skip_news:
        run("src.news", ["--all"] + pages)
    if not args.skip_market:
        run("src.market", ["--all"])

    health_check()


if __name__ == "__main__":
    main()
